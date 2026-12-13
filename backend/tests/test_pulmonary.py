"""Unit tests for PulmonarySubagent and BaseOrganSubagent hybrid outputs."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.data.etl_icu import FEATURE_NAMES  # noqa: E402
from backend.subagents.pulmonary_agent import PulmonarySubagent  # noqa: E402

WEIGHTS_DIR = PROJECT_ROOT / "backend" / "weights"


def _make_raw_row(**overrides: float) -> np.ndarray:
    """Create a baseline stable 12-feature raw state row with optional overrides."""
    defaults = {
        "pao2_fio2_ratio": 400.0,
        "ventilator_peep": 5.0,
        "serum_creatinine": 0.9,
        "urine_output_ml_hr": 60.0,
        "total_bilirubin": 0.8,
        "ast_level": 25.0,
        "mean_arterial_pressure": 85.0,
        "heart_rate": 78.0,
        "gcs_score": 15.0,
        "serum_sodium": 140.0,
        "core_temp_f": 98.6,
        "serum_lactate": 1.2,
    }
    defaults.update(overrides)
    return np.array([defaults[name] for name in FEATURE_NAMES], dtype=np.float32)


def test_pulmonary_output_shapes_and_bounds() -> None:
    agent = PulmonarySubagent()
    if (WEIGHTS_DIR / "pulmonary_rf.joblib").exists() and (
        WEIGHTS_DIR / "pulmonary_nn.pt"
    ).exists():
        agent.load_checkpoints(WEIGHTS_DIR)

    batch_size = 4
    scaled_batch = torch.randn(batch_size, 12, dtype=torch.float32)
    raw_batch = np.stack(
        [
            _make_raw_row(),
            _make_raw_row(pao2_fio2_ratio=140.0, ventilator_peep=12.0),
            _make_raw_row(pao2_fio2_ratio=185.0, ventilator_peep=8.0),
            _make_raw_row(pao2_fio2_ratio=280.0, ventilator_peep=10.0),
        ],
        axis=0,
    )

    out = agent(scaled_batch, raw_state=raw_batch)

    assert out["rf_risk"].shape == (batch_size, 1)
    assert out["action_deltas"].shape == (batch_size, 5)
    assert out["veto_mask"].shape == (batch_size, 5)
    assert out["veto_mask"].dtype == torch.bool
    assert torch.all(out["rf_risk"] >= 0.0) and torch.all(out["rf_risk"] <= 1.0)
    assert torch.all(out["action_deltas"] >= -1.0) and torch.all(
        out["action_deltas"] <= 1.0
    )


def test_pulmonary_hard_red_line_hypoxic_ventilator_veto() -> None:
    agent = PulmonarySubagent()

    # Case 1: Hypoxic & high PEEP -> intermittent hemodialysis (index 4) MUST be vetoed
    hypoxic_vent_row = _make_raw_row(pao2_fio2_ratio=135.0, ventilator_peep=14.0)
    veto_mask, reasons = agent.check_hard_red_lines(hypoxic_vent_row)
    assert veto_mask.shape == (5,)
    assert veto_mask.dtype == bool
    assert bool(veto_mask[4]) is True
    assert not np.any(veto_mask[:4])
    assert len(reasons) == 1
    assert "intermittent_hd_disconnect" in reasons[0]

    # Case 2: Only PEEP >= 10 -> index 4 MUST be vetoed
    high_peep_row = _make_raw_row(pao2_fio2_ratio=240.0, ventilator_peep=10.0)
    veto_mask_peep, reasons_peep = agent.check_hard_red_lines(high_peep_row)
    assert bool(veto_mask_peep[4]) is True
    assert len(reasons_peep) == 1

    # Case 3: Stable patient -> no vetoes
    stable_row = _make_raw_row(pao2_fio2_ratio=350.0, ventilator_peep=5.0)
    veto_mask_stable, reasons_stable = agent.check_hard_red_lines(stable_row)
    assert not np.any(veto_mask_stable)
    assert reasons_stable == []
