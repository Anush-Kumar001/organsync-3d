"""
One-time conversion script: extract all 6 PyTorch .pt state_dicts into
backend/nn_weights.npz and verify pure NumPy forward-pass parity within 1e-6.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn

WEIGHTS_DIR = Path(__file__).resolve().parent
BACKEND_DIR = WEIGHTS_DIR.parent
OUT_NPZ = BACKEND_DIR / "nn_weights.npz"

ORGANS = ["pulmonary", "renal", "hepatic", "cardio", "neuro"]


def _build_organ_mlp() -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(13, 64),
        nn.LayerNorm(64),
        nn.SiLU(),
        nn.Dropout(0.1),
        nn.Linear(64, 32),
        nn.SiLU(),
        nn.Linear(32, 5),
        nn.Tanh(),
    )


def _build_survival_mlp() -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(22, 64),
        nn.LayerNorm(64),
        nn.SiLU(),
        nn.Linear(64, 32),
        nn.SiLU(),
        nn.Linear(32, 1),
        nn.Sigmoid(),
    )


def _layer_norm_np(
    x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5
) -> np.ndarray:
    x64 = x.astype(np.float64)
    mean = x64.mean(axis=-1, keepdims=True)
    var = x64.var(axis=-1, keepdims=True)
    norm = (x64 - mean) / np.sqrt(var + eps)
    return (norm * gamma.astype(np.float64) + beta.astype(np.float64)).astype(np.float32)


def _silu_np(x: np.ndarray) -> np.ndarray:
    return x * (1.0 / (1.0 + np.exp(-np.clip(x, -88.0, 88.0))))


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -88.0, 88.0)))


def _forward_organ_np(x: np.ndarray, npz: Dict[str, np.ndarray], prefix: str) -> np.ndarray:
    h = x @ npz[f"{prefix}/0.weight"].T + npz[f"{prefix}/0.bias"]
    h = _layer_norm_np(h, npz[f"{prefix}/1.weight"], npz[f"{prefix}/1.bias"])
    h = _silu_np(h)
    h = h @ npz[f"{prefix}/4.weight"].T + npz[f"{prefix}/4.bias"]
    h = _silu_np(h)
    h = h @ npz[f"{prefix}/6.weight"].T + npz[f"{prefix}/6.bias"]
    return np.tanh(h).astype(np.float32)


def _forward_survival_np(x: np.ndarray, npz: Dict[str, np.ndarray]) -> np.ndarray:
    h = x @ npz["survival_net/0.weight"].T + npz["survival_net/0.bias"]
    h = _layer_norm_np(h, npz["survival_net/1.weight"], npz["survival_net/1.bias"])
    h = _silu_np(h)
    h = h @ npz["survival_net/3.weight"].T + npz["survival_net/3.bias"]
    h = _silu_np(h)
    h = h @ npz["survival_net/5.weight"].T + npz["survival_net/5.bias"]
    return _sigmoid_np(h).astype(np.float32)


def main() -> None:
    arrays: Dict[str, np.ndarray] = {}
    rng = np.random.default_rng(42)

    for organ in ORGANS:
        pt_path = WEIGHTS_DIR / f"{organ}_nn.pt"
        model = _build_organ_mlp()
        state_dict = torch.load(pt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)
        model.eval()

        for k, v in state_dict.items():
            arrays[f"{organ}/{k}"] = v.detach().cpu().numpy().astype(np.float32)

        x_np = rng.normal(size=(32, 13)).astype(np.float32)
        with torch.no_grad():
            pt_out = model(torch.from_numpy(x_np)).numpy()
        np_out = _forward_organ_np(x_np, arrays, organ)
        max_diff = float(np.max(np.abs(pt_out - np_out)))
        print(f"[{organ}] max |PyTorch - NumPy| = {max_diff:.2e}")
        assert max_diff < 1e-6, f"Parity check failed for {organ}: {max_diff}"

    surv_path = WEIGHTS_DIR / "survival_net.pt"
    surv_model = _build_survival_mlp()
    surv_sd = torch.load(surv_path, map_location="cpu", weights_only=True)
    surv_model.load_state_dict(surv_sd)
    surv_model.eval()

    for k, v in surv_sd.items():
        arrays[f"survival_net/{k}"] = v.detach().cpu().numpy().astype(np.float32)

    x_surv = rng.normal(size=(32, 22)).astype(np.float32)
    with torch.no_grad():
        pt_surv = surv_model(torch.from_numpy(x_surv)).numpy()
    np_surv = _forward_survival_np(x_surv, arrays)
    surv_diff = float(np.max(np.abs(pt_surv - np_surv)))
    print(f"[survival_net] max |PyTorch - NumPy| = {surv_diff:.2e}")
    assert surv_diff < 1e-6, f"Parity check failed for survival_net: {surv_diff}"

    np.savez_compressed(OUT_NPZ, **arrays)
    size_kb = OUT_NPZ.stat().st_size / 1024.0
    print(f"Saved {OUT_NPZ} ({len(arrays)} tensors, {size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
