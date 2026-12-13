"""
Subagent #3: Hepatic Organ Subagent (organ_index=2).
Estimates hepatic failure risk, predicts 4-hour hepatic deltas across
5 guideline-aligned ICU interventions, and enforces metabolic-load safety rules.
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


class HepaticSubagent(BaseOrganSubagent):
    """Hepatic subagent (organ_index=2)."""

    def __init__(self) -> None:
        super().__init__(organ_name="hepatic", organ_index=2)

    def check_hard_red_lines(
        self,
        raw_state_row: Union[np.ndarray, torch.Tensor, Sequence[float], Dict[str, float]],
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Hepatic Hard Red Line:
        When total_bilirubin > 4.0 or ast_level > 300, flag hepatic dysfunction,
        boost synergy preference for active_targeted_cooling (index 2) and
        sepsis_resus_norepi_abx (index 0), and penalize hepatotoxic metabolic load.
        """
        state = self._row_to_dict(raw_state_row)
        veto_mask = np.zeros(self.NUM_ACTIONS, dtype=bool)
        veto_reasons: List[str] = []

        bili = state["total_bilirubin"]
        ast = state["ast_level"]

        if bili > 4.0 or ast > 300.0:
            triggers = []
            if bili > 4.0:
                triggers.append(f"total_bilirubin={bili:.2f} > 4.0")
            if ast > 300.0:
                triggers.append(f"AST={ast:.1f} > 300")
            veto_reasons.append(
                f"SYNERGY [active_targeted_cooling, sepsis_resus_norepi_abx]: {', '.join(triggers)} — "
                "boosting hepatic-sparing perfusion & cooling while penalizing hepatotoxic metabolic load."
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
            deltas = out["action_deltas"].clone()
            for i in range(raw_np.shape[0]):
                state = self._row_to_dict(raw_np[i])
                if state["total_bilirubin"] > 4.0 or state["ast_level"] > 300.0:
                    deltas[i, 0] = torch.clamp(deltas[i, 0] - 0.15, -1.0, 1.0)  # sepsis_resus_norepi_abx
                    deltas[i, 2] = torch.clamp(deltas[i, 2] - 0.30, -1.0, 1.0)  # active_targeted_cooling
                    deltas[i, 4] = torch.clamp(deltas[i, 4] + 0.25, -1.0, 1.0)  # metabolic load penalty
            out["action_deltas"] = deltas
        return out


def train_hepatic_subagent(
    data_path: Path = DEFAULT_DATA_PATH,
    weights_dir: Path = DEFAULT_WEIGHTS_DIR,
) -> Tuple[HepaticSubagent, float, float]:
    agent = HepaticSubagent()
    return train_organ_subagent(agent, data_path=data_path, weights_dir=weights_dir)  # type: ignore[return-value]


if __name__ == "__main__":
    train_hepatic_subagent()
