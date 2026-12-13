"""
Shared hybrid organ subagent architecture combining:
1. A calibrated scikit-learn RandomForestClassifier for current organ failure risk.
2. A PyTorch MLP (action_effect_net) predicting 4-hour organ deltas across 5 actions.
3. Deterministic clinical safety "Hard Red Line" veto rules.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier

from backend.data.etl_icu import ACTION_NAMES, FEATURE_NAMES


class BaseOrganSubagent(nn.Module):
    """Base class for hybrid RF + MLP + Hard-Red-Line ICU organ subagents."""

    STATE_DIM: int = 12
    NUM_ACTIONS: int = 5

    def __init__(self, organ_name: str, organ_index: int) -> None:
        super().__init__()
        self.organ_name = organ_name
        self.organ_index = organ_index
        self.feature_names = list(FEATURE_NAMES)
        self.action_names = list(ACTION_NAMES)

        base_rf = RandomForestClassifier(
            n_estimators=150,
            max_depth=8,
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        )
        self.rf_model = CalibratedClassifierCV(
            estimator=base_rf,
            method="sigmoid",
            cv=3,
        )
        self._rf_fitted = False

        # Takes [scaled_state (12), rf_risk (1)] -> 13 dims, outputs 5 action deltas in [-1, +1]
        self.action_effect_net = nn.Sequential(
            nn.Linear(13, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 5),
            nn.Tanh(),
        )

    def _row_to_dict(
        self, raw_state_row: Union[np.ndarray, torch.Tensor, Sequence[float], Dict[str, float]]
    ) -> Dict[str, float]:
        """Convert a single 12-feature raw state row into a named feature dictionary."""
        if isinstance(raw_state_row, dict):
            return {k: float(v) for k, v in raw_state_row.items()}
        if isinstance(raw_state_row, torch.Tensor):
            arr = raw_state_row.detach().cpu().numpy().reshape(-1)
        else:
            arr = np.asarray(raw_state_row, dtype=np.float32).reshape(-1)
        if arr.shape[0] != self.STATE_DIM:
            raise ValueError(
                f"Expected raw_state_row of length {self.STATE_DIM}, got {arr.shape[0]}"
            )
        return {name: float(arr[i]) for i, name in enumerate(self.feature_names)}

    def check_hard_red_lines(
        self,
        raw_state_row: Union[np.ndarray, torch.Tensor, Sequence[float], Dict[str, float]],
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Evaluate deterministic clinical safety rules for a single patient state.

        Returns:
            veto_mask: boolean np.ndarray of shape (5,) where True marks a blocked action.
            veto_reasons: list of human-readable veto explanations.
        """
        veto_mask = np.zeros(self.NUM_ACTIONS, dtype=bool)
        veto_reasons: List[str] = []
        return veto_mask, veto_reasons

    def estimate_rf_risk(
        self, scaled_state: Union[np.ndarray, torch.Tensor]
    ) -> torch.Tensor:
        """Estimate organ failure probability [batch, 1] using the fitted Random Forest."""
        if isinstance(scaled_state, torch.Tensor):
            device = scaled_state.device
            x_np = scaled_state.detach().cpu().numpy()
        else:
            device = next(self.action_effect_net.parameters()).device
            x_np = np.asarray(scaled_state, dtype=np.float32)

        if x_np.ndim == 1:
            x_np = x_np.reshape(1, -1)

        if not self._rf_fitted:
            probs = np.full((x_np.shape[0], 1), 0.5, dtype=np.float32)
        else:
            raw_probs = self.rf_model.predict_proba(x_np)
            if raw_probs.shape[1] == 2:
                probs = raw_probs[:, 1:2].astype(np.float32)
            else:
                probs = np.full(
                    (x_np.shape[0], 1),
                    float(self.rf_model.classes_[0]),
                    dtype=np.float32,
                )

        return torch.from_numpy(probs).to(device=device, dtype=torch.float32)

    def predict_action_deltas(
        self, scaled_state: torch.Tensor, rf_risk: torch.Tensor
    ) -> torch.Tensor:
        """Forward pass through action_effect_net given [scaled_state (12), rf_risk (1)]."""
        if scaled_state.ndim == 1:
            scaled_state = scaled_state.unsqueeze(0)
        if rf_risk.ndim == 1:
            rf_risk = rf_risk.unsqueeze(-1)
        x_in = torch.cat([scaled_state, rf_risk], dim=-1)
        return self.action_effect_net(x_in)

    def forward(
        self,
        scaled_state: Union[np.ndarray, torch.Tensor],
        raw_state: Optional[Union[np.ndarray, torch.Tensor]] = None,
    ) -> Dict[str, Any]:
        """
        Run full hybrid inference:
          - rf_risk: Tensor[batch, 1]
          - action_deltas: Tensor[batch, 5]
          - veto_mask: BoolTensor[batch, 5]
          - veto_reasons: List[List[str]]
        """
        device = next(self.action_effect_net.parameters()).device
        if not isinstance(scaled_state, torch.Tensor):
            scaled_t = torch.as_tensor(scaled_state, dtype=torch.float32, device=device)
        else:
            scaled_t = scaled_state.to(device=device, dtype=torch.float32)

        if scaled_t.ndim == 1:
            scaled_t = scaled_t.unsqueeze(0)

        batch_size = scaled_t.shape[0]
        rf_risk = self.estimate_rf_risk(scaled_t)
        action_deltas = self.predict_action_deltas(scaled_t, rf_risk)

        veto_rows: List[np.ndarray] = []
        reasons_batch: List[List[str]] = []

        if raw_state is not None:
            if isinstance(raw_state, torch.Tensor):
                raw_np = raw_state.detach().cpu().numpy()
            else:
                raw_np = np.asarray(raw_state, dtype=np.float32)
            if raw_np.ndim == 1:
                raw_np = raw_np.reshape(1, -1)
            for i in range(batch_size):
                mask, reasons = self.check_hard_red_lines(raw_np[i])
                veto_rows.append(mask)
                reasons_batch.append(reasons)
        else:
            for _ in range(batch_size):
                veto_rows.append(np.zeros(self.NUM_ACTIONS, dtype=bool))
                reasons_batch.append([])

        veto_mask = torch.as_tensor(
            np.stack(veto_rows, axis=0), dtype=torch.bool, device=device
        )

        return {
            "rf_risk": rf_risk,
            "action_deltas": action_deltas,
            "veto_mask": veto_mask,
            "veto_reasons": reasons_batch,
        }

    def save_checkpoints(self, weights_dir: Union[str, Path]) -> Tuple[Path, Path]:
        """Save {organ}_rf.joblib and {organ}_nn.pt into weights_dir."""
        wdir = Path(weights_dir)
        wdir.mkdir(parents=True, exist_ok=True)
        rf_path = wdir / f"{self.organ_name}_rf.joblib"
        nn_path = wdir / f"{self.organ_name}_nn.pt"

        joblib.dump({"model": self.rf_model, "fitted": self._rf_fitted}, rf_path)
        torch.save(self.action_effect_net.state_dict(), nn_path)
        return rf_path, nn_path

    def load_checkpoints(self, weights_dir: Union[str, Path]) -> None:
        """Load {organ}_rf.joblib and {organ}_nn.pt from weights_dir."""
        wdir = Path(weights_dir)
        rf_path = wdir / f"{self.organ_name}_rf.joblib"
        nn_path = wdir / f"{self.organ_name}_nn.pt"

        rf_bundle = joblib.load(rf_path)
        self.rf_model = rf_bundle["model"]
        self._rf_fitted = bool(rf_bundle.get("fitted", True))

        state_dict = torch.load(nn_path, map_location="cpu", weights_only=True)
        self.action_effect_net.load_state_dict(state_dict)
        self.action_effect_net.eval()


def train_organ_subagent(
    agent: BaseOrganSubagent,
    data_path: Union[str, Path],
    weights_dir: Union[str, Path],
    epochs: int = 25,
    batch_size: int = 256,
    lr: float = 1e-3,
    seed: int = 42,
) -> Tuple[BaseOrganSubagent, float, float]:
    """
    Shared training routine for any BaseOrganSubagent:
      1. Patient-grouped 80/20 split on processed_icu.npz.
      2. Fit RandomForestClassifier on y_organ_risk[:, organ_index].
      3. Train action_effect_net with MSELoss on y_action_deltas[:, organ_index, :].
      4. Save {organ}_rf.joblib and {organ}_nn.pt to weights_dir.
    Returns (agent, val_auroc, val_mse).
    """
    from sklearn.metrics import mean_squared_error, roc_auc_score
    from sklearn.model_selection import GroupShuffleSplit
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    np.random.seed(seed)

    data = np.load(data_path)
    X_scaled = data["X_state"].astype(np.float32)
    idx = agent.organ_index
    y_risk = data["y_organ_risk"][:, idx].astype(np.int64)
    y_deltas = data["y_action_deltas"][:, idx, :].astype(np.float32)
    patient_ids = data["patient_ids"]

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_idx, val_idx = next(splitter.split(X_scaled, y_risk, groups=patient_ids))

    X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
    y_risk_train, y_risk_val = y_risk[train_idx], y_risk[val_idx]
    y_delta_train, y_delta_val = y_deltas[train_idx], y_deltas[val_idx]

    agent.rf_model.fit(X_train, y_risk_train)
    agent._rf_fitted = True

    rf_val_probs = agent.rf_model.predict_proba(X_val)[:, 1]
    val_auroc = float(roc_auc_score(y_risk_val, rf_val_probs))

    rf_train_risk = agent.estimate_rf_risk(X_train)
    rf_val_risk = agent.estimate_rf_risk(X_val)

    train_ds = TensorDataset(
        torch.from_numpy(X_train),
        rf_train_risk,
        torch.from_numpy(y_delta_train),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(
        agent.action_effect_net.parameters(), lr=lr, weight_decay=1e-4
    )
    criterion = nn.MSELoss()

    agent.action_effect_net.train()
    for _epoch in range(epochs):
        for bx, brf, by in train_loader:
            optimizer.zero_grad()
            preds = agent.predict_action_deltas(bx, brf)
            loss = criterion(preds, by)
            loss.backward()
            optimizer.step()

    agent.action_effect_net.eval()
    with torch.no_grad():
        val_preds = agent.predict_action_deltas(
            torch.from_numpy(X_val), rf_val_risk
        ).numpy()
    val_mse = float(mean_squared_error(y_delta_val, val_preds))

    rf_path, nn_path = agent.save_checkpoints(weights_dir)
    print(f"[{agent.organ_name.capitalize()}] Validation AUROC: {val_auroc:.4f} | MSE: {val_mse:.6f} | Saved: {rf_path.name}, {nn_path.name}")
    return agent, val_auroc, val_mse
