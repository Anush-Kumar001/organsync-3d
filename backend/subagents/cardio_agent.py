"""
Subagent #4: Cardiovascular Organ Subagent (organ_index=3).
Estimates cardiovascular failure risk, predicts 4-hour hemodynamic deltas across
5 guideline-aligned ICU interventions, and enforces Hard Red Line safety vetoes.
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


class CardioSubagent(BaseOrganSubagent):
    """Cardiovascular subagent (organ_index=3)."""

    def __init__(self) -> None:
        super().__init__(organ_name="cardio", organ_index=3)

    def check_hard_red_lines(
        self,
        raw_state_row: Union[np.ndarray, torch.Tensor, Sequence[float], Dict[str, float]],
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Cardio Hard Red Lines:
        - Veto index 3 (gated_bedside_crrt) AND index 4 (intermittent_hd_disconnect)
          whenever mean_arterial_pressure < 65 mmHg.
        - Veto index 4 (intermittent_hd_disconnect) when serum_lactate > 3.5.
        """
        state = self._row_to_dict(raw_state_row)
        veto_mask = np.zeros(self.NUM_ACTIONS, dtype=bool)
        veto_reasons: List[str] = []

        map_val = state["mean_arterial_pressure"]
        lactate = state["serum_lactate"]

        if map_val < 65.0:
            veto_mask[3] = True
            veto_mask[4] = True
            veto_reasons.append(
                "VETO [gated_bedside_crrt, intermittent_hd_disconnect]: Hemodynamic Shield: "
                "MAP < 65 mmHg — restore perfusion with fluids + norepinephrine before starting extracorporeal filtration."
            )
        elif lactate > 3.5:
            veto_mask[4] = True
            veto_reasons.append(
                f"VETO [intermittent_hd_disconnect]: lactate={lactate:.2f} > 3.5 — "
                "standalone high-rate fluid removal risks hemodynamic collapse."
            )

        return veto_mask, veto_reasons


def train_cardio_subagent(
    data_path: Path = DEFAULT_DATA_PATH,
    weights_dir: Path = DEFAULT_WEIGHTS_DIR,
) -> Tuple[CardioSubagent, float, float]:
    agent = CardioSubagent()
    return train_organ_subagent(agent, data_path=data_path, weights_dir=weights_dir)  # type: ignore[return-value]


if __name__ == "__main__":
    train_cardio_subagent()
