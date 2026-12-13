"""Unit tests for MultiOrganSynergyCoordinator on the 107°F multi-organ crisis case."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.coordinator.synergy_coordinator import MultiOrganSynergyCoordinator  # noqa: E402
from backend.data.etl_icu import FEATURE_NAMES  # noqa: E402

WEIGHTS_DIR = PROJECT_ROOT / "backend" / "weights"


def test_alcohol_crisis_107f_synergy_and_veto(capsys) -> None:
    assert (WEIGHTS_DIR / "survival_net.pt").exists(), "survival_net.pt must be trained first"
    coordinator = MultiOrganSynergyCoordinator(weights_dir=WEIGHTS_DIR)

    crisis_values = {
        "pao2_fio2_ratio": 110.0,
        "ventilator_peep": 14.0,
        "serum_creatinine": 4.2,
        "urine_output_ml_hr": 12.0,
        "total_bilirubin": 8.4,
        "ast_level": 620.0,
        "mean_arterial_pressure": 58.0,
        "heart_rate": 136.0,
        "gcs_score": 9.0,
        "serum_sodium": 156.0,
        "core_temp_f": 107.0,
        "serum_lactate": 4.8,
    }
    raw_state = np.array(
        [[crisis_values[name] for name in FEATURE_NAMES]], dtype=np.float32
    )

    out = coordinator(raw_state)

    assert out["organ_risks"].shape == (1, 5)
    assert out["action_deltas"].shape == (1, 5, 5)
    assert out["veto_masks"].shape == (1, 5, 5)

    vetoed = out["vetoed_actions"][0]
    vetoed_names = {v["action_name"] for v in vetoed}
    assert "intermittent_hd_disconnect" in vetoed_names
    assert "gated_bedside_crrt" in vetoed_names  # Cardio Red Line vetoes CRRT while MAP < 65

    top_protocols = out["top_protocols"][0]
    assert len(top_protocols) >= 1
    assert len(top_protocols) <= 3

    # Verify >= 3 organs saved simultaneously in the top protocol
    best_proto = top_protocols[0]
    assert best_proto["num_organs_saved"] >= 3

    # Verify guideline-ordered Hour 0-1 bundle & cooling/ventilation are selected
    selected_actions = {
        a for proto in top_protocols for a in proto["action_names"]
    }
    assert "sepsis_resus_norepi_abx" in selected_actions
    assert "lung_protective_vent" in selected_actions
    assert "active_targeted_cooling" in selected_actions

    # Verify Hour 0-1 precedes Hour 1-4 in step_sequence
    assert best_proto["step_sequence"][0].startswith("[Hour 0-1]")

    base_surv = float(out["baseline_survival_prob"][0, 0].item())
    post_surv = float(out["post_synergy_survival_prob"][0, 0].item())
    milestones = out["milestone_survival_probs"]

    assert 0.0 <= base_surv <= 1.0
    assert 0.0 <= post_surv <= 1.0
    assert post_surv >= base_surv

    print(f"\nBaseline Survival Prob:     {base_surv:.4f}")
    print(f"Post-Synergy Survival Prob: {post_surv:.4f}")
    print(
        f"Milestones -> Hour 1: {milestones['hour_1'][0]:.4f}, "
        f"Hour 4: {milestones['hour_4'][0]:.4f}, "
        f"Hour 24: {milestones['hour_24'][0]:.4f}"
    )
    print(f"Top Protocol: {best_proto['action_names']} | Organs Saved ({best_proto['num_organs_saved']}): {best_proto['organs_saved']}")
    print(f"Vetoed Actions: {sorted(vetoed_names)}")
