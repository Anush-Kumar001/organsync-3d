"""Pure NumPy neural network inference helpers (replaces PyTorch at runtime)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Union

import numpy as np

DEFAULT_NPZ_PATH = Path(__file__).resolve().parent / "nn_weights.npz"


def load_nn_weights(npz_path: Union[str, Path] = DEFAULT_NPZ_PATH) -> Dict[str, np.ndarray]:
    """Load exported neural network tensors from nn_weights.npz into memory."""
    with np.load(npz_path) as data:
        return {k: data[k].astype(np.float32) for k in data.files}


def layer_norm_np(
    x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5
) -> np.ndarray:
    x64 = x.astype(np.float64)
    mean = x64.mean(axis=-1, keepdims=True)
    var = x64.var(axis=-1, keepdims=True)
    norm = (x64 - mean) / np.sqrt(var + eps)
    return (norm * gamma.astype(np.float64) + beta.astype(np.float64)).astype(np.float32)


def silu_np(x: np.ndarray) -> np.ndarray:
    return (x * (1.0 / (1.0 + np.exp(-np.clip(x, -88.0, 88.0))))).astype(np.float32)


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(x, -88.0, 88.0)))).astype(np.float32)


def forward_organ_mlp(
    x: np.ndarray, weights: Dict[str, np.ndarray], prefix: str
) -> np.ndarray:
    """Forward pass for organ action_effect_net [batch, 13] -> [batch, 5]."""
    h = x @ weights[f"{prefix}/0.weight"].T + weights[f"{prefix}/0.bias"]
    h = layer_norm_np(h, weights[f"{prefix}/1.weight"], weights[f"{prefix}/1.bias"])
    h = silu_np(h)
    h = h @ weights[f"{prefix}/4.weight"].T + weights[f"{prefix}/4.bias"]
    h = silu_np(h)
    h = h @ weights[f"{prefix}/6.weight"].T + weights[f"{prefix}/6.bias"]
    return np.tanh(h).astype(np.float32)


def forward_survival_mlp(
    x: np.ndarray, weights: Dict[str, np.ndarray], prefix: str = "survival_net"
) -> np.ndarray:
    """Forward pass for survival_net [batch, 22] -> [batch, 1]."""
    h = x @ weights[f"{prefix}/0.weight"].T + weights[f"{prefix}/0.bias"]
    h = layer_norm_np(h, weights[f"{prefix}/1.weight"], weights[f"{prefix}/1.bias"])
    h = silu_np(h)
    h = h @ weights[f"{prefix}/3.weight"].T + weights[f"{prefix}/3.bias"]
    h = silu_np(h)
    h = h @ weights[f"{prefix}/5.weight"].T + weights[f"{prefix}/5.bias"]
    return sigmoid_np(h).astype(np.float32)
