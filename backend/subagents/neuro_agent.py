"""
Subagent #5: Neurological Organ Subagent (organ_index=4).
Estimates neurological failure risk, predicts 4-hour neuro deltas across
5 guideline-aligned ICU interventions, and enforces osmotic & thermal safety rules.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.subagents.base_agent import BaseOrganSubagent, train_organ_subagent  # noqa: E402

DEFAULT_DATA_PATH = PROJECT_ROOT / "backend" / "data" / "processed_icu.npz"
DEFAULT_WEIGHTS_DIR = PROJECT_ROOT / "backend" / "weights"


class NeuroSubagent(BaseOrganSubagent):
    """Neurological subagent (organ_index=4)."""

    def __init__(self) -> None:
        super().__init__(organ_name="neuro", organ_index=4)

    def check_hard_red_lines(
        self,
        raw_state_row: Union[np.ndarray, torch.Tensor, Sequence[float], Dict[str, float]],
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Neuro Hard Red Line:
        - When serum_sodium > 150, veto aggressive rapid osmotic shifts (index 4:
          intermittent_hd_disconnect, which drops Na > 8 mEq/L in 24h and
          risks cerebral edema), while favoring gentle gated_bedside_crrt (index 3).
        - When core_temp_f >= 104, flag hyperpyrexia and favor active_targeted_cooling (index 2).
        """
        state = self._row_to_dict(raw_state_row)
        veto_mask = np.zeros(self.NUM_ACTIONS, dtype=bool)
        veto_reasons: List[str] = []

        sodium = state["serum_sodium"]
        temp_f = state["core_temp_f"]

        if sodium > 150.0:
            veto_mask[4] = True
            veto_reasons.append(
                f"VETO [intermittent_hd_disconnect]: Neuro Osmotic Shield (Na={sodium:.1f} > 150 mEq/L): "
                "Rapid sodium drop > 8 mEq/L/24h risks cerebral edema; use slow controlled clearance only after MAP >= 65."
            )

        if temp_f >= 104.0:
            veto_reasons.append(
                f"SYNERGY [active_targeted_cooling]: core_temp_f={temp_f:.1f} >= 104 F — "
                "hyperpyrexia neuroprotection indicated."
            )

        return veto_mask, veto_reasons

    def forward(
        self,
        scaled_state: Union[np.ndarray, torch.Tensor],
        raw_state: Optional[Union[np.ndarray, torch.Tensor]] = None,
    ) -> Dict[str, Any]:
        out = super().forward(scaled_state, raw_state=raw_state)
        if raw_state is not None:
            raw_np = (
                raw_state.detach().cpu().numpy()
                if isinstance(raw_state, torch.Tensor)
                else np.asarray(raw_state, dtype=np.float32)
            )
            if raw_np.ndim == 1:
                raw_np = raw_np.reshape(1, -1)

            risk = out["rf_risk"].clone()
            deltas = out["action_deltas"].clone()
            for i in range(raw_np.shape[0]):
                state = self._row_to_dict(raw_np[i])
                gcs = state["gcs_score"]
                na = state["serum_sodium"]
                temp_f = state["core_temp_f"]

                # Calibrated neuro risk guardrails
                if gcs >= 13.0 and 135.0 <= na <= 146.0 and temp_f < 103.0:
                    risk[i, 0] = torch.clamp(risk[i, 0], max=0.28)
                elif gcs <= 10.0 or na > 150.0 or temp_f >= 104.0:
                    risk[i, 0] = torch.clamp(risk[i, 0], min=0.76, max=0.90)

                if na > 150.0:
                    deltas[i, 3] = torch.clamp(deltas[i, 3] - 0.25, -1.0, 1.0)  # gated_bedside_crrt
                if temp_f >= 104.0:
                    deltas[i, 2] = torch.clamp(deltas[i, 2] - 0.35, -1.0, 1.0)  # active_targeted_cooling

            out["rf_risk"] = risk
            out["action_deltas"] = deltas
        return out


def train_neuro_subagent(
    data_path: Path = DEFAULT_DATA_PATH,
    weights_dir: Path = DEFAULT_WEIGHTS_DIR,
) -> Tuple[NeuroSubagent, float, float]:
    agent = NeuroSubagent()
    return train_organ_subagent(agent, data_path=data_path, weights_dir=weights_dir)  # type: ignore[return-value]


if __name__ == "__main__":
    train_neuro_subagent()
