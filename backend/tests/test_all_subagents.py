"""Comprehensive unit tests across all 5 organ subagents."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.data.etl_icu import FEATURE_NAMES  # noqa: E402
from backend.subagents.cardio_agent import CardioSubagent  # noqa: E402
from backend.subagents.hepatic_agent import HepaticSubagent  # noqa: E402
from backend.subagents.neuro_agent import NeuroSubagent  # noqa: E402
from backend.subagents.pulmonary_agent import PulmonarySubagent  # noqa: E402
from backend.subagents.renal_agent import RenalSubagent  # noqa: E402

WEIGHTS_DIR = PROJECT_ROOT / "backend" / "weights"


def _make_raw_row(**overrides: float) -> np.ndarray:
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


@pytest.mark.parametrize(
    "agent_cls,organ_name",
    [
        (PulmonarySubagent, "pulmonary"),
        (RenalSubagent, "renal"),
        (HepaticSubagent, "hepatic"),
        (CardioSubagent, "cardio"),
        (NeuroSubagent, "neuro"),
    ],
)
def test_subagent_checkpoints_and_shapes(agent_cls, organ_name: str) -> None:
    agent = agent_cls()
    assert (WEIGHTS_DIR / f"{organ_name}_rf.joblib").exists()
    assert (WEIGHTS_DIR / f"{organ_name}_nn.pt").exists()
    agent.load_checkpoints(WEIGHTS_DIR)

    batch_size = 3
    scaled = torch.randn(batch_size, 12, dtype=torch.float32)
    raw = np.stack([_make_raw_row() for _ in range(batch_size)], axis=0)
    out = agent(scaled, raw_state=raw)

    assert out["rf_risk"].shape == (batch_size, 1)
    assert out["action_deltas"].shape == (batch_size, 5)
    assert out["veto_mask"].shape == (batch_size, 5)
    assert out["veto_mask"].dtype == torch.bool
    assert torch.all(out["action_deltas"] >= -1.0) and torch.all(
        out["action_deltas"] <= 1.0
    )


def test_renal_hard_red_lines() -> None:
    agent = RenalSubagent()
    # STARRT-AKI shield: Cr < 4.0, Na <= 150, Lactate <= 4.5 -> veto index 3 (gated_bedside_crrt)
    early_aki_row = _make_raw_row(
        mean_arterial_pressure=72.0,
        urine_output_ml_hr=15.0,
        serum_creatinine=3.1,
        serum_sodium=141.0,
        serum_lactate=2.5,
    )
    veto_mask, reasons = agent.check_hard_red_lines(early_aki_row)
    assert bool(veto_mask[3]) is True
    assert any("Renal Shield" in r for r in reasons)
    assert any("severe_oliguria" in r for r in reasons)


def test_hepatic_synergy_and_metabolic_penalty() -> None:
    agent = HepaticSubagent()
    agent.load_checkpoints(WEIGHTS_DIR)
    hepatic_row = _make_raw_row(total_bilirubin=5.5, ast_level=450.0)
    stable_row = _make_raw_row()

    veto_mask, reasons = agent.check_hard_red_lines(hepatic_row)
    assert not np.any(veto_mask)
    assert any("active_targeted_cooling" in r for r in reasons)

    scaled = torch.zeros(1, 12, dtype=torch.float32)
    out_hep = agent(scaled, raw_state=hepatic_row)
    out_ok = agent(scaled, raw_state=stable_row)
    # active_targeted_cooling (idx 2) and sepsis_resus_norepi_abx (idx 0) should be more favorable (lower delta)
    assert out_hep["action_deltas"][0, 2] <= out_ok["action_deltas"][0, 2]
    assert out_hep["action_deltas"][0, 0] <= out_ok["action_deltas"][0, 0]


def test_cardio_hard_red_lines() -> None:
    agent = CardioSubagent()
    shock_row = _make_raw_row(mean_arterial_pressure=58.0, serum_lactate=4.2)
    veto_mask, reasons = agent.check_hard_red_lines(shock_row)
    assert bool(veto_mask[3]) is True
    assert bool(veto_mask[4]) is True
    assert any("Hemodynamic Shield" in r for r in reasons)


def test_neuro_hard_red_lines() -> None:
    agent = NeuroSubagent()
    agent.load_checkpoints(WEIGHTS_DIR)
    neuro_row = _make_raw_row(serum_sodium=155.0, core_temp_f=104.8)
    veto_mask, reasons = agent.check_hard_red_lines(neuro_row)
    assert bool(veto_mask[4]) is True
    assert any("Neuro Osmotic Shield" in r for r in reasons)
    assert any("active_targeted_cooling" in r for r in reasons)

    # Low risk when GCS >= 13 and Na in 135-146
    mild_row = _make_raw_row(gcs_score=14.0, serum_sodium=140.0, core_temp_f=98.6)
    out_mild = agent(torch.zeros(1, 12, dtype=torch.float32), raw_state=mild_row)
    assert float(out_mild["rf_risk"][0, 0].item()) < 0.30
