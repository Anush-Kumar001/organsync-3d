"""
Shared hybrid organ subagent architecture combining:
1. A calibrated scikit-learn RandomForestClassifier for current organ failure risk.
2. A pure NumPy MLP (loaded from backend/nn_weights.npz) predicting 4-hour organ deltas.
3. Deterministic clinical safety "Hard Red Line" veto rules.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier

from backend.constants import ACTION_NAMES, FEATURE_NAMES
from backend.nn_numpy import DEFAULT_NPZ_PATH, forward_organ_mlp, load_nn_weights


class BaseOrganSubagent:
    """Base class for hybrid RF + NumPy-MLP + Hard-Red-Line ICU organ subagents."""

    STATE_DIM: int = 12
    NUM_ACTIONS: int = 5

    def __init__(self, organ_name: str, organ_index: int) -> None:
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
        self._nn_weights: Optional[Dict[str, np.ndarray]] = None

    def _row_to_dict(
        self, raw_state_row: Union[np.ndarray, Sequence[float], Dict[str, float]]
    ) -> Dict[str, float]:
        """Convert a single 12-feature raw state row into a named feature dictionary."""
        if isinstance(raw_state_row, dict):
            return {k: float(v) for k, v in raw_state_row.items()}
        arr = np.asarray(raw_state_row, dtype=np.float32).reshape(-1)
        if arr.shape[0] != self.STATE_DIM:
            raise ValueError(
                f"Expected raw_state_row of length {self.STATE_DIM}, got {arr.shape[0]}"
            )
        return {name: float(arr[i]) for i, name in enumerate(self.feature_names)}

    def check_hard_red_lines(
        self,
        raw_state_row: Union[np.ndarray, Sequence[float], Dict[str, float]],
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Evaluate deterministic clinical safety rules for a single patient state.

        Returns:
            veto_mask: boolean np.ndarray of shape (5,) where True marks a blocked action.
            veto_reasons: list of human-readable veto explanations.
        """
        return np.zeros(self.NUM_ACTIONS, dtype=bool), []

    def estimate_rf_risk(self, scaled_state: np.ndarray) -> np.ndarray:
        """Estimate organ failure probability [batch, 1] using the fitted Random Forest."""
        x_np = np.asarray(scaled_state, dtype=np.float32)
        if x_np.ndim == 1:
            x_np = x_np.reshape(1, -1)

        if not self._rf_fitted:
            return np.full((x_np.shape[0], 1), 0.5, dtype=np.float32)

        raw_probs = self.rf_model.predict_proba(x_np)
        if raw_probs.shape[1] == 2:
            return raw_probs[:, 1:2].astype(np.float32)
        return np.full(
            (x_np.shape[0], 1),
            float(self.rf_model.classes_[0]),
            dtype=np.float32,
        )

    def predict_action_deltas(
        self, scaled_state: np.ndarray, rf_risk: np.ndarray
    ) -> np.ndarray:
        """Pure NumPy forward pass given [scaled_state (12), rf_risk (1)]."""
        s_np = np.asarray(scaled_state, dtype=np.float32)
        r_np = np.asarray(rf_risk, dtype=np.float32)
        if s_np.ndim == 1:
            s_np = s_np.reshape(1, -1)
        if r_np.ndim == 1:
            r_np = r_np.reshape(-1, 1)

        if self._nn_weights is None:
            if DEFAULT_NPZ_PATH.exists():
                self._nn_weights = load_nn_weights(DEFAULT_NPZ_PATH)
            else:
                return np.zeros((s_np.shape[0], self.NUM_ACTIONS), dtype=np.float32)

        x_in = np.concatenate([s_np, r_np], axis=-1)
        return forward_organ_mlp(x_in, self._nn_weights, self.organ_name)

    def forward(
        self,
        scaled_state: np.ndarray,
        raw_state: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Run full hybrid inference in pure NumPy:
          - rf_risk: np.ndarray[batch, 1]
          - action_deltas: np.ndarray[batch, 5]
          - veto_mask: np.ndarray[batch, 5] (bool)
          - veto_reasons: List[List[str]]
        """
        scaled_np = np.asarray(scaled_state, dtype=np.float32)
        if scaled_np.ndim == 1:
            scaled_np = scaled_np.reshape(1, -1)

        batch_size = scaled_np.shape[0]
        rf_risk = self.estimate_rf_risk(scaled_np)
        action_deltas = self.predict_action_deltas(scaled_np, rf_risk)

        veto_rows: List[np.ndarray] = []
        reasons_batch: List[List[str]] = []

        if raw_state is not None:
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

        veto_mask = np.stack(veto_rows, axis=0).astype(bool)

        return {
            "rf_risk": rf_risk,
            "action_deltas": action_deltas,
            "veto_mask": veto_mask,
            "veto_reasons": reasons_batch,
        }

    def __call__(
        self,
        scaled_state: np.ndarray,
        raw_state: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        return self.forward(scaled_state, raw_state=raw_state)

    def load_checkpoints(
        self,
        weights_dir: Union[str, Path],
        nn_weights: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        """Load {organ}_rf.joblib and NumPy MLP weights from nn_weights.npz."""
        wdir = Path(weights_dir)
        rf_path = wdir / f"{self.organ_name}_rf.joblib"
        rf_bundle = joblib.load(rf_path)
        self.rf_model = rf_bundle["model"]
        self._rf_fitted = bool(rf_bundle.get("fitted", True))

        if nn_weights is not None:
            self._nn_weights = nn_weights
        else:
            npz_path = wdir.parent / "nn_weights.npz"
            if not npz_path.exists():
                npz_path = DEFAULT_NPZ_PATH
            self._nn_weights = load_nn_weights(npz_path)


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
    Offline training routine (imports torch lazily only when training).
    Saves {organ}_rf.joblib and {organ}_nn.pt to weights_dir.
    """
    import torch
    import torch.nn as nn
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

    mlp = nn.Sequential(
        nn.Linear(13, 64),
        nn.LayerNorm(64),
        nn.SiLU(),
        nn.Dropout(0.1),
        nn.Linear(64, 32),
        nn.SiLU(),
        nn.Linear(32, 5),
        nn.Tanh(),
    )

    train_ds = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(rf_train_risk),
        torch.from_numpy(y_delta_train),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(mlp.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.MSELoss()

    mlp.train()
    for _epoch in range(epochs):
        for bx, brf, by in train_loader:
            optimizer.zero_grad()
            preds = mlp(torch.cat([bx, brf], dim=-1))
            loss = criterion(preds, by)
            loss.backward()
            optimizer.step()

    mlp.eval()
    with torch.no_grad():
        val_preds = mlp(
            torch.cat([torch.from_numpy(X_val), torch.from_numpy(rf_val_risk)], dim=-1)
        ).numpy()
    val_mse = float(mean_squared_error(y_delta_val, val_preds))

    wdir = Path(weights_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    rf_path = wdir / f"{agent.organ_name}_rf.joblib"
    nn_path = wdir / f"{agent.organ_name}_nn.pt"
    joblib.dump({"model": agent.rf_model, "fitted": agent._rf_fitted}, rf_path)
    torch.save(mlp.state_dict(), nn_path)

    print(
        f"[{agent.organ_name.capitalize()}] Validation AUROC: {val_auroc:.4f} | "
        f"MSE: {val_mse:.6f} | Saved: {rf_path.name}, {nn_path.name}"
    )
    return agent, val_auroc, val_mse
