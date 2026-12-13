"""FastAPI TestClient tests for GET /api/presets and POST /api/analyze."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.api.main import app  # noqa: E402


def test_runtime_has_no_torch_or_etl_pandas() -> None:
    assert "torch" not in sys.modules
    assert "backend.data.etl_icu" not in sys.modules


def test_presets_endpoint() -> None:
    with TestClient(app) as client:
        resp = client.get("/api/presets")
        assert resp.status_code == 200
        data = resp.json()
        presets = data["presets"]
        assert set(presets.keys()) == {
            "hyperpyrexia_alcohol_crisis",
            "septic_shock_ards",
            "hepatorenal_decompensation",
            "stable_recovery_baseline",
        }
        assert len(data["real_cohort_benchmarks"]) == 3
        for key, item in presets.items():
            assert item["id"] == key
            assert len(item["vitals"]) == 12


def test_analyze_endpoint_crisis_and_latency() -> None:
    with TestClient(app) as client:
        presets = client.get("/api/presets").json()["presets"]
        crisis_vitals = presets["hyperpyrexia_alcohol_crisis"]["vitals"]

        resp = client.post("/api/analyze", json=crisis_vitals)
        assert resp.status_code == 200
        body = resp.json()

        assert len(body["organ_states"]) == 5
        for org in body["organ_states"]:
            assert set(org.keys()) == {
                "name",
                "failure_risk",
                "status_level",
                "predicted_deltas_by_action",
            }
            assert len(org["predicted_deltas_by_action"]) == 5

        assert body["top_synergy_protocol"] is not None
        assert body["top_synergy_protocol"]["num_organs_saved"] >= 3
        assert isinstance(body["alternative_protocols"], list)

        vetoed_actions = {v["action"] for v in body["vetoed_interventions"]}
        assert "intermittent_hd_disconnect" in vetoed_actions
        assert "gated_bedside_crrt" in vetoed_actions

        surv = body["survival_metrics"]
        assert surv["post_synergy_prob"] >= surv["baseline_prob"]
        assert len(surv["baseline_range"]) == 2
        assert len(surv["synergy_range"]) == 2
        assert len(surv["estimated_lift_range"]) == 2
        assert "eICU-CRD" in surv["data_source"]
        assert "Not Clinically Validated" in surv["validation_status"]
        assert len(surv["timeline_curve"]) == 4
        assert [pt["hour"] for pt in surv["timeline_curve"]] == [0, 1, 4, 24]

        # Verify Septic Shock + ARDS risk differentiation
        septic_vitals = presets["septic_shock_ards"]["vitals"]
        septic_body = client.post("/api/analyze", json=septic_vitals).json()
        septic_risks = {o["name"]: o["failure_risk"] for o in septic_body["organ_states"]}
        assert septic_risks["cardio"] > septic_risks["neuro"]
        assert septic_risks["pulmonary"] > septic_risks["hepatic"]
        assert septic_risks["neuro"] < 0.30

        print(f"\nAPI /api/analyze inference_ms: {body['inference_ms']} ms | Septic risks: {septic_risks}")
        assert body["inference_ms"] < 1000.0


def test_voice_command_endpoint() -> None:
    with TestClient(app) as client:
        presets = client.get("/api/presets").json()["presets"]
        base_state = presets["hyperpyrexia_alcohol_crisis"]["vitals"]

        # 1. Explicit regex update
        resp1 = client.post(
            "/api/voice-command",
            json={
                "transcript": "Set MAP to 70 and drop temp to 99",
                "current_state": base_state,
            },
        )
        assert resp1.status_code == 200
        d1 = resp1.json()
        assert d1["updated_state"]["mean_arterial_pressure"] == 70.0
        assert d1["updated_state"]["core_temp_f"] == 99.0
        assert d1["updated_state"]["serum_creatinine"] == base_state["serum_creatinine"]
        assert len(d1["matched_changes"]) == 2
        assert "analysis" in d1 and len(d1["voice_summary_text"]) > 10

        # 2. Multi-symptom clinical narrative fallback
        stable_state = presets["stable_recovery_baseline"]["vitals"]
        resp2 = client.post(
            "/api/voice-command",
            json={
                "transcript": "Patient is hypotensive with severe fever and oliguric renal failure",
                "current_state": stable_state,
            },
        )
        assert resp2.status_code == 200
        d2 = resp2.json()
        assert d2["updated_state"]["mean_arterial_pressure"] < 60.0
        assert d2["updated_state"]["core_temp_f"] >= 104.0
        assert d2["updated_state"]["urine_output_ml_hr"] <= 15.0
        assert len(d2["matched_changes"]) >= 3
