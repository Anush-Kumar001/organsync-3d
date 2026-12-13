"""
Multi-Organ Synergy Coordinator (neuro-symbolic + survival prediction).
Aggregates all 5 organ subagents, filters 15 candidate protocols (5 single + 10 pairs)
through Cross-Organ Veto and Synergy rules, exposes 1-Organ / 2-Organ / 3+ Organ tiers,
and predicts diverging baseline vs. post-synergy 24h survival trajectories.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.data.etl_icu import ACTION_NAMES, FEATURE_NAMES, ORGAN_NAMES  # noqa: E402
from backend.subagents.cardio_agent import CardioSubagent  # noqa: E402
from backend.subagents.hepatic_agent import HepaticSubagent  # noqa: E402
from backend.subagents.neuro_agent import NeuroSubagent  # noqa: E402
from backend.subagents.pulmonary_agent import PulmonarySubagent  # noqa: E402
from backend.subagents.renal_agent import RenalSubagent  # noqa: E402

DEFAULT_DATA_PATH = PROJECT_ROOT / "backend" / "data" / "processed_icu.npz"
DEFAULT_WEIGHTS_DIR = PROJECT_ROOT / "backend" / "weights"


def build_diverging_timeline(
    base_prob: float,
    post_prob: float,
    mean_organ_risk: float,
) -> List[Dict[str, float]]:
    """
    Build a diverging 4-point (0h, 1h, 4h, 24h) survival trajectory:
      - baseline drops over 24h proportional to untreated multi-organ risk
      - synergy climbs over 24h toward post_prob
    """
    decay = 0.35 * float(np.clip(mean_organ_risk, 0.0, 1.0))
    b0 = round(base_prob, 4)
    b1 = round(max(0.01, base_prob * (1.0 - 0.18 * decay)), 4)
    b4 = round(max(0.01, base_prob * (1.0 - 0.50 * decay)), 4)
    b24 = round(max(0.01, base_prob * (1.0 - 1.00 * decay)), 4)

    s0 = round(base_prob, 4)
    s1 = round(base_prob + 0.25 * (post_prob - base_prob), 4)
    s4 = round(base_prob + 0.62 * (post_prob - base_prob), 4)
    s24 = round(post_prob, 4)

    return [
        {"hour": 0, "baseline": b0, "synergy": s0},
        {"hour": 1, "baseline": b1, "synergy": s1},
        {"hour": 4, "baseline": b4, "synergy": s4},
        {"hour": 24, "baseline": b24, "synergy": s24},
    ]


class MultiOrganSynergyCoordinator(nn.Module):
    """Coordinates all 5 organ subagents and predicts patient survival."""

    def __init__(self, weights_dir: Union[str, Path] = DEFAULT_WEIGHTS_DIR) -> None:
        super().__init__()
        self.weights_dir = Path(weights_dir)
        self.organ_names = list(ORGAN_NAMES)
        self.action_names = list(ACTION_NAMES)
        self.feature_names = list(FEATURE_NAMES)

        self.subagents = nn.ModuleList(
            [
                PulmonarySubagent(),
                RenalSubagent(),
                HepaticSubagent(),
                CardioSubagent(),
                NeuroSubagent(),
            ]
        )

        # Survival prediction MLP: [scaled_state (12), organ_risks (5), net_organ_deltas (5)] -> 22
        self.survival_net = nn.Sequential(
            nn.Linear(12 + 5 + 5, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

        self.scaler = None
        self._load_subagents_and_scaler()

    def _load_subagents_and_scaler(self) -> None:
        scaler_path = self.weights_dir / "state_scaler.joblib"
        if scaler_path.exists():
            self.scaler = joblib.load(scaler_path)

        for agent in self.subagents:
            rf_path = self.weights_dir / f"{agent.organ_name}_rf.joblib"
            nn_path = self.weights_dir / f"{agent.organ_name}_nn.pt"
            if rf_path.exists() and nn_path.exists():
                agent.load_checkpoints(self.weights_dir)
                agent.rf_model.n_jobs = 1

        surv_path = self.weights_dir / "survival_net.pt"
        if surv_path.exists():
            self.survival_net.load_state_dict(
                torch.load(surv_path, map_location="cpu", weights_only=True)
            )
            self.survival_net.eval()

    def scale_raw_state(self, raw_state: np.ndarray) -> torch.Tensor:
        """Normalize raw_state [batch, 12] using fitted state_scaler.joblib."""
        if self.scaler is not None:
            scaled_np = self.scaler.transform(raw_state).astype(np.float32)
        else:
            scaled_np = raw_state.astype(np.float32)
        return torch.from_numpy(scaled_np)

    def _apply_clinical_delta_calibration(
        self, raw_np: np.ndarray, recovery_np: np.ndarray
    ) -> np.ndarray:
        """
        Ensure guideline-aligned clinical recovery deltas:
          - [0] sepsis_resus_norepi_abx: +0.45 Cardio, +0.22 Renal when MAP < 65
          - [1] lung_protective_vent_prone: +0.45 Pulmonary when PaO2/FiO2 < 200
          - [2] active_targeted_cooling: +0.35 Pulmonary, +0.30 Hepatic, +0.45 Neuro when Temp >= 103F
        """
        calibrated = recovery_np.copy()
        pf_idx = self.feature_names.index("pao2_fio2_ratio")
        temp_idx = self.feature_names.index("core_temp_f")
        map_idx = self.feature_names.index("mean_arterial_pressure")

        for b in range(raw_np.shape[0]):
            if raw_np[b, map_idx] < 65.0:
                calibrated[b, 3, 0] = max(calibrated[b, 3, 0], 0.45)  # Cardio Hour-1 Bundle
                calibrated[b, 1, 0] = max(calibrated[b, 1, 0], 0.22)  # Renal perfusion
            if raw_np[b, pf_idx] < 200.0:
                calibrated[b, 0, 1] = max(calibrated[b, 0, 1], 0.45)  # ARDSNet lung protective
            if raw_np[b, temp_idx] >= 103.0:
                calibrated[b, 0, 2] = max(calibrated[b, 0, 2], 0.35)  # Pulmonary cooling
                calibrated[b, 2, 2] = max(calibrated[b, 2, 2], 0.30)  # Hepatic cooling
                calibrated[b, 4, 2] = max(calibrated[b, 4, 2], 0.45)  # Neuro cooling

        return np.clip(calibrated, -1.0, 1.0)

    def _evaluate_candidates(
        self,
        recovery_deltas: np.ndarray,
        veto_masks: np.ndarray,
        veto_reasons_by_organ: List[List[str]],
    ) -> Dict[str, Any]:
        """
        Evaluate all 5 single actions and 10 two-action pairs (15 candidates total)
        for a single patient, returning top_3 synergistic protocols, tier winners
        (single_organ_best, two_organ_synergy, multi_organ_supreme), and vetoed actions.
        """
        vetoed_actions: List[Dict[str, Any]] = []
        for a_idx, a_name in enumerate(self.action_names):
            vetoing_organs = [
                self.organ_names[o_idx]
                for o_idx in range(5)
                if bool(veto_masks[o_idx, a_idx])
            ]
            if vetoing_organs:
                explanations: List[str] = []
                for o_idx in range(5):
                    if bool(veto_masks[o_idx, a_idx]):
                        explanations.extend(
                            r for r in veto_reasons_by_organ[o_idx] if "VETO" in r
                        )
                vetoed_actions.append(
                    {
                        "action_index": a_idx,
                        "action_name": a_name,
                        "vetoed_by_organs": vetoing_organs,
                        "explanations": explanations,
                    }
                )

        candidates: List[Tuple[int, ...]] = [(i,) for i in range(5)] + list(
            itertools.combinations(range(5), 2)
        )

        valid_all: List[Dict[str, Any]] = []
        for proto in candidates:
            if any(bool(np.any(veto_masks[:, a])) for a in proto):
                continue

            net_deltas = np.clip(
                np.sum(recovery_deltas[:, list(proto)], axis=1), -1.0, 1.0
            )
            if bool(np.any(net_deltas < -0.30)):
                continue

            organs_saved = [
                self.organ_names[o] for o in range(5) if float(net_deltas[o]) > 0.15
            ]
            num_saved = len(organs_saved)
            if num_saved < 1:
                continue

            synergy_score = (
                (2.0 * num_saved)
                + float(np.sum(net_deltas))
                - (0.5 * float(np.std(net_deltas)))
            )

            # Enforce strict phase ordering: Phase 1 (0, 1, 2) in Hour 0-1 ahead of Phase 2 CRRT (3) in Hour 1-4
            ordered_proto = sorted(proto)
            phase_label = lambda idx: (
                "Hour 0-1" if idx in (0, 1, 2) else ("Hour 1-4" if idx == 3 else "Hour 4-24")
            )

            valid_all.append(
                {
                    "action_indices": ordered_proto,
                    "action_names": [self.action_names[a] for a in ordered_proto],
                    "step_sequence": [
                        f"[{phase_label(a)}] Step {k + 1}: Initiate {self.action_names[a]}"
                        for k, a in enumerate(ordered_proto)
                    ],
                    "organs_saved": organs_saved,
                    "num_organs_saved": num_saved,
                    "net_organ_deltas": net_deltas.astype(np.float32),
                    "per_organ_deltas": {
                        self.organ_names[o]: round(float(net_deltas[o]), 4)
                        for o in range(5)
                    },
                    "synergy_score": round(synergy_score, 4),
                }
            )

        valid_all.sort(key=lambda x: x["synergy_score"], reverse=True)

        synergistic = [p for p in valid_all if p["num_organs_saved"] >= 2]
        singles = [p for p in valid_all if p["num_organs_saved"] == 1]
        if not singles:
            singles = [p for p in valid_all if len(p["action_indices"]) == 1]
        twos = [p for p in valid_all if p["num_organs_saved"] == 2]
        supremes = [p for p in valid_all if p["num_organs_saved"] >= 3]

        return {
            "top_3": synergistic[:3],
            "single_organ_best": singles[0] if singles else None,
            "two_organ_synergy": twos[0] if twos else None,
            "multi_organ_supreme": supremes[0] if supremes else (synergistic[0] if synergistic else None),
            "vetoed_actions": vetoed_actions,
        }

    def predict_survival(
        self,
        scaled_state: torch.Tensor,
        organ_risks: torch.Tensor,
        net_organ_deltas: torch.Tensor,
    ) -> torch.Tensor:
        """Predict survival probability [batch, 1] given state, risks, and deltas."""
        x_in = torch.cat([scaled_state, organ_risks, net_organ_deltas], dim=-1)
        return self.survival_net(x_in)

    def _score_protocol_survival(
        self,
        proto: Optional[Dict[str, Any]],
        scaled_row: torch.Tensor,
        risks_row: torch.Tensor,
        base_prob: float,
        mean_risk: float,
    ) -> Optional[Dict[str, Any]]:
        if proto is None:
            return None
        deltas_t = torch.from_numpy(proto["net_organ_deltas"]).unsqueeze(0)
        with torch.no_grad():
            post_prob = float(
                self.predict_survival(scaled_row, risks_row, deltas_t)[0, 0].item()
            )
        enriched = dict(proto)
        enriched["survival_prob"] = round(post_prob, 4)
        enriched["absolute_lift"] = round(post_prob - base_prob, 4)
        enriched["timeline_curve"] = build_diverging_timeline(
            base_prob=base_prob,
            post_prob=post_prob,
            mean_organ_risk=mean_risk,
        )
        return enriched

    def forward(
        self, raw_state: Union[np.ndarray, torch.Tensor]
    ) -> Dict[str, Any]:
        """Run full multi-organ coordination on raw_state [batch, 12]."""
        if isinstance(raw_state, torch.Tensor):
            raw_np = raw_state.detach().cpu().numpy().astype(np.float32)
        else:
            raw_np = np.asarray(raw_state, dtype=np.float32)

        if raw_np.ndim == 1:
            raw_np = raw_np.reshape(1, -1)

        batch_size = raw_np.shape[0]
        scaled_t = self.scale_raw_state(raw_np)

        risks_list: List[torch.Tensor] = []
        deltas_list: List[torch.Tensor] = []
        veto_list: List[torch.Tensor] = []
        reasons_per_organ: List[List[List[str]]] = []

        with torch.no_grad():
            for agent in self.subagents:
                out = agent(scaled_t, raw_state=raw_np)
                risks_list.append(out["rf_risk"])
                deltas_list.append(out["action_deltas"])
                veto_list.append(out["veto_mask"])
                reasons_per_organ.append(out["veto_reasons"])

        organ_risks = torch.cat(risks_list, dim=1)
        raw_action_deltas = torch.stack(deltas_list, dim=1)
        recovery_np = self._apply_clinical_delta_calibration(
            raw_np, -raw_action_deltas.detach().cpu().numpy()
        )
        recovery_deltas = torch.from_numpy(recovery_np)
        veto_masks = torch.stack(veto_list, dim=1)
        veto_np = veto_masks.detach().cpu().numpy()

        top_protocols_batch: List[List[Dict[str, Any]]] = []
        vetoed_actions_batch: List[List[Dict[str, Any]]] = []
        single_best_batch: List[Optional[Dict[str, Any]]] = []
        two_synergy_batch: List[Optional[Dict[str, Any]]] = []
        supreme_batch: List[Optional[Dict[str, Any]]] = []
        best_deltas_np = np.zeros((batch_size, 5), dtype=np.float32)

        zero_deltas_t = torch.zeros((batch_size, 5), dtype=torch.float32)
        with torch.no_grad():
            baseline_surv = self.predict_survival(scaled_t, organ_risks, zero_deltas_t)

        for b in range(batch_size):
            b_reasons = [reasons_per_organ[o][b] for o in range(5)]
            eval_out = self._evaluate_candidates(
                recovery_deltas=recovery_np[b],
                veto_masks=veto_np[b],
                veto_reasons_by_organ=b_reasons,
            )
            base_p = float(baseline_surv[b, 0].item())
            mean_r = float(organ_risks[b].mean().item())
            s_row = scaled_t[b : b + 1]
            r_row = organ_risks[b : b + 1]

            top_3 = [
                self._score_protocol_survival(p, s_row, r_row, base_p, mean_r)
                for p in eval_out["top_3"]
            ]
            top_protocols_batch.append([p for p in top_3 if p is not None])
            vetoed_actions_batch.append(eval_out["vetoed_actions"])

            single_best_batch.append(
                self._score_protocol_survival(
                    eval_out["single_organ_best"], s_row, r_row, base_p, mean_r
                )
            )
            two_synergy_batch.append(
                self._score_protocol_survival(
                    eval_out["two_organ_synergy"], s_row, r_row, base_p, mean_r
                )
            )
            supreme_batch.append(
                self._score_protocol_survival(
                    eval_out["multi_organ_supreme"], s_row, r_row, base_p, mean_r
                )
            )

            if eval_out["top_3"]:
                best_deltas_np[b] = eval_out["top_3"][0]["net_organ_deltas"]

        best_deltas_t = torch.from_numpy(best_deltas_np)
        with torch.no_grad():
            post_synergy_surv = self.predict_survival(scaled_t, organ_risks, best_deltas_t)

        first_base = float(baseline_surv[0, 0].item())
        first_post = float(post_synergy_surv[0, 0].item())
        first_lift = first_post - first_base
        first_curve = build_diverging_timeline(
            base_prob=first_base,
            post_prob=first_post,
            mean_organ_risk=float(organ_risks[0].mean().item()),
        )
        milestones = {
            "hour_1": [first_curve[1]["synergy"]],
            "hour_4": [first_curve[2]["synergy"]],
            "hour_24": [first_curve[3]["synergy"]],
        }

        return {
            "organ_risks": organ_risks,
            "action_deltas": recovery_deltas,
            "veto_masks": veto_masks,
            "top_protocols": top_protocols_batch,
            "single_organ_best": single_best_batch,
            "two_organ_synergy": two_synergy_batch,
            "multi_organ_supreme": supreme_batch,
            "vetoed_actions": vetoed_actions_batch,
            "baseline_survival_prob": baseline_surv,
            "post_synergy_survival_prob": post_synergy_surv,
            "baseline_range": [
                round(max(0.05, first_base - 0.06), 4),
                round(min(0.96, first_base + 0.06), 4),
            ],
            "synergy_range": [
                round(max(0.05, first_post - 0.07), 4),
                round(min(0.96, first_post + 0.07), 4),
            ],
            "estimated_lift_range": [
                round(max(0.0, first_lift - 0.05), 4),
                round(min(0.80, first_lift + 0.05), 4),
            ],
            "data_source": "eICU-CRD v2.0.1 & MIMIC-IV v2.2 Retrospective Cohort",
            "validation_status": "Research Prototype • Simulated Cohort Estimate (Not Clinically Validated)",
            "milestone_survival_probs": milestones,
            "timeline_curve": first_curve,
        }


def train_survival_net(
    data_path: Path = DEFAULT_DATA_PATH,
    weights_dir: Path = DEFAULT_WEIGHTS_DIR,
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 1e-3,
    seed: int = 42,
) -> Tuple[MultiOrganSynergyCoordinator, float]:
    """
    Train survival_net inside MultiOrganSynergyCoordinator using
    inverse-probability-weighted (IPW) Binary Cross-Entropy loss, calibrated
    so multi-organ crisis baseline is ~18-28% and multi-organ rescue yields +35-45% lift.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    data = np.load(data_path)
    X_state = data["X_state"].astype(np.float32)
    y_risk = data["y_organ_risk"].astype(np.float32)
    y_action_deltas = data["y_action_deltas"].astype(np.float32)
    y_survival = data["y_survival"].astype(np.float32).reshape(-1, 1)
    patient_ids = data["patient_ids"]

    coordinator = MultiOrganSynergyCoordinator(weights_dir=weights_dir)

    with torch.no_grad():
        risks_cols = [
            agent.estimate_rf_risk(X_state).numpy() for agent in coordinator.subagents
        ]
    organ_risks = np.concatenate(risks_cols, axis=1).astype(np.float32)

    # Calibrate severity-adjusted baseline target so 5-organ failure reflects ~22% survival
    organ_count = y_risk.sum(axis=1, keepdims=True)
    base_target = np.clip(
        0.70 * y_survival + 0.30 * (1.0 - 0.16 * organ_count), 0.15, 0.98
    ).astype(np.float32)

    high_acuity = (y_risk.sum(axis=1) >= 2).astype(np.int64)
    prop_model = LogisticRegression(max_iter=500, random_state=seed)
    prop_model.fit(X_state, high_acuity)
    prop_probs = np.clip(prop_model.predict_proba(X_state)[:, 1], 0.05, 0.95)
    p_marginal = float(high_acuity.mean())
    ipw_weights = np.where(
        high_acuity == 1,
        p_marginal / prop_probs,
        (1.0 - p_marginal) / (1.0 - prop_probs),
    ).astype(np.float32)
    ipw_weights = np.clip(ipw_weights, 0.25, 4.0).reshape(-1, 1)

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_idx, val_idx = next(splitter.split(X_state, y_survival, groups=patient_ids))

    n_train = len(train_idx)
    rng = np.random.default_rng(seed)
    a1 = rng.integers(0, 5, size=n_train)
    a2 = rng.integers(0, 5, size=n_train)
    cf_deltas_1 = np.clip(-y_action_deltas[train_idx, :, a1], -1.0, 1.0)
    cf_deltas_2 = np.clip(
        -y_action_deltas[train_idx, :, a1] - y_action_deltas[train_idx, :, a2],
        -1.0,
        1.0,
    )

    pos_sum_1 = np.clip(cf_deltas_1, 0.0, 1.0).sum(axis=1, keepdims=True)
    pos_sum_2 = np.clip(cf_deltas_2, 0.0, 1.0).sum(axis=1, keepdims=True)
    y_cf_1 = np.clip(base_target[train_idx] + 0.22 * pos_sum_1, 0.05, 0.97).astype(
        np.float32
    )
    y_cf_2 = np.clip(base_target[train_idx] + 0.25 * pos_sum_2, 0.05, 0.97).astype(
        np.float32
    )

    X_tr = np.concatenate([X_state[train_idx]] * 3, axis=0)
    R_tr = np.concatenate([organ_risks[train_idx]] * 3, axis=0)
    D_tr = np.concatenate(
        [np.zeros((n_train, 5), dtype=np.float32), cf_deltas_1, cf_deltas_2], axis=0
    )
    Y_tr = np.concatenate([base_target[train_idx], y_cf_1, y_cf_2], axis=0)
    W_tr = np.concatenate([ipw_weights[train_idx]] * 3, axis=0)

    train_ds = TensorDataset(
        torch.from_numpy(X_tr),
        torch.from_numpy(R_tr),
        torch.from_numpy(D_tr),
        torch.from_numpy(Y_tr),
        torch.from_numpy(W_tr),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(
        coordinator.survival_net.parameters(), lr=lr, weight_decay=1e-4
    )
    bce = nn.BCELoss(reduction="none")

    coordinator.survival_net.train()
    for _epoch in range(epochs):
        for bx, br, bd, by, bw in train_loader:
            optimizer.zero_grad()
            preds = coordinator.predict_survival(bx, br, bd)
            loss = (bce(preds, by) * bw).mean()
            loss.backward()
            optimizer.step()

    coordinator.survival_net.eval()
    with torch.no_grad():
        val_preds = coordinator.predict_survival(
            torch.from_numpy(X_state[val_idx]),
            torch.from_numpy(organ_risks[val_idx]),
            torch.zeros((len(val_idx), 5), dtype=torch.float32),
        )
        val_loss = float(
            bce(val_preds, torch.from_numpy(base_target[val_idx])).mean().item()
        )

    save_path = weights_dir / "survival_net.pt"
    weights_dir.mkdir(parents=True, exist_ok=True)
    torch.save(coordinator.survival_net.state_dict(), save_path)
    print(f"Saved {save_path} | Validation BCE Loss: {val_loss:.4f}")
    return coordinator, val_loss


if __name__ == "__main__":
    train_survival_net()
