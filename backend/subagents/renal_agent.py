"""
Subagent #2: Renal Organ Subagent (organ_index=1).
Estimates renal failure risk, predicts 4-hour renal deltas across
5 guideline-aligned ICU interventions, and enforces STARRT-AKI & hemodynamic safety rules.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Union

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.subagents.base_agent import BaseOrganSubagent, train_organ_subagent  # noqa: E402

DEFAULT_DATA_PATH = PROJECT_ROOT / "backend" / "data" / "processed_icu.npz"
DEFAULT_WEIGHTS_DIR = PROJECT_ROOT / "backend" / "weights"


class RenalSubagent(BaseOrganSubagent):
    """Renal subagent (organ_index=1)."""

    def __init__(self) -> None:
        super().__init__(organ_name="renal", organ_index=1)

    def check_hard_red_lines(
        self,
        raw_state_row: Union[np.ndarray, torch.Tensor, Sequence[float], Dict[str, float]],
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Renal Hard Red Lines:
        - STARRT-AKI Shield: Veto index 3 (gated_bedside_crrt) if
          serum_creatinine < 4.0 AND serum_sodium <= 150 AND serum_lactate <= 4.5.
        - Veto index 4 (intermittent_hd_disconnect) when mean_arterial_pressure < 60.
        - Flag severe oliguria when urine_output_ml_hr < 20 and serum_creatinine > 2.5.
        """
        state = self._row_to_dict(raw_state_row)
        veto_mask = np.zeros(self.NUM_ACTIONS, dtype=bool)
        veto_reasons: List[str] = []

        map_val = state["mean_arterial_pressure"]
        uo = state["urine_output_ml_hr"]
        creat = state["serum_creatinine"]
        sodium = state["serum_sodium"]
        lactate = state["serum_lactate"]

        if creat < 4.0 and sodium <= 150.0 and lactate <= 4.5:
            veto_mask[3] = True
            veto_reasons.append(
                "VETO [gated_bedside_crrt]: Renal Shield: Oliguria/creatinine rise without "
                "refractory acidosis, severe hypernatremia, or uremia does not warrant early CRRT."
            )

        if map_val < 60.0:
            veto_mask[4] = True
            veto_reasons.append(
                f"VETO [intermittent_hd_disconnect]: MAP={map_val:.1f} < 60 mmHg — "
                "rapid uncorrected fluid depletion without vasopressor support risks renal ischemia."
            )

        if uo < 20.0 and creat > 2.5:
            veto_reasons.append(
                f"FLAG [severe_oliguria]: urine_output={uo:.1f} mL/hr (< 20) and "
                f"serum_creatinine={creat:.2f} mg/dL (> 2.5) — severe oliguric AKI."
            )

        return veto_mask, veto_reasons


def train_renal_subagent(
    data_path: Path = DEFAULT_DATA_PATH,
    weights_dir: Path = DEFAULT_WEIGHTS_DIR,
) -> Tuple[RenalSubagent, float, float]:
    agent = RenalSubagent()
    return train_organ_subagent(agent, data_path=data_path, weights_dir=weights_dir)  # type: ignore[return-value]


if __name__ == "__main__":
    train_renal_subagent()
