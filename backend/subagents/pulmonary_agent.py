"""
Subagent #1: Pulmonary Organ Subagent (organ_index=0).
Estimates pulmonary failure risk, predicts 4-hour respiratory deltas across
5 guideline-aligned ICU interventions, and enforces Hard Red Line safety vetoes.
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


class PulmonarySubagent(BaseOrganSubagent):
    """Pulmonary subagent (organ_index=0)."""

    def __init__(self) -> None:
        super().__init__(organ_name="pulmonary", organ_index=0)

    def check_hard_red_lines(
        self,
        raw_state_row: Union[np.ndarray, torch.Tensor, Sequence[float], Dict[str, float]],
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Pulmonary Hard Red Line:
        Veto index 4 (intermittent_hd_disconnect) whenever
        pao2_fio2_ratio < 200 or ventilator_peep >= 10.
        """
        state = self._row_to_dict(raw_state_row)
        veto_mask = np.zeros(self.NUM_ACTIONS, dtype=bool)
        veto_reasons: List[str] = []

        pf_ratio = state["pao2_fio2_ratio"]
        peep = state["ventilator_peep"]

        if pf_ratio < 200.0 or peep >= 10.0:
            veto_mask[4] = True
            triggers = []
            if pf_ratio < 200.0:
                triggers.append(f"PaO2/FiO2={pf_ratio:.1f} < 200")
            if peep >= 10.0:
                triggers.append(f"PEEP={peep:.1f} >= 10")
            veto_reasons.append(
                f"VETO [intermittent_hd_disconnect]: Pulmonary Shield ({', '.join(triggers)}): "
                "Disconnecting hypoxic ventilated patient risks acute alveolar collapse."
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
                if state["pao2_fio2_ratio"] < 200.0:
                    # Strong positive recovery (+0.45 -> -0.45 risk delta) for lung_protective_vent_prone (idx 1)
                    deltas[i, 1] = torch.clamp(
                        torch.minimum(deltas[i, 1], torch.tensor(-0.45)), -1.0, 1.0
                    )
            out["action_deltas"] = deltas
        return out


def train_pulmonary_subagent(
    data_path: Path = DEFAULT_DATA_PATH,
    weights_dir: Path = DEFAULT_WEIGHTS_DIR,
) -> Tuple[PulmonarySubagent, float, float]:
    agent = PulmonarySubagent()
    return train_organ_subagent(agent, data_path=data_path, weights_dir=weights_dir)  # type: ignore[return-value]


if __name__ == "__main__":
    train_pulmonary_subagent()
