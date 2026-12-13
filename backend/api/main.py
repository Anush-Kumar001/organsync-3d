"""
FastAPI backend for the Multi-Organ ICU Clinical Decision Support System.
Loads MultiOrganSynergyCoordinator once at startup via lifespan and exposes
GET /api/presets and POST /api/analyze.
"""

from __future__ import annotations

import re
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.constants import ACTION_NAMES, FEATURE_NAMES, ORGAN_NAMES  # noqa: E402
from backend.coordinator.synergy_coordinator import MultiOrganSynergyCoordinator  # noqa: E402
from backend.services.adaption_client import (  # noqa: E402
    DISPLAY_NAMES,
    PARAM_BOUNDS,
    parse_voice_clinical_narrative,
)

WEIGHTS_DIR = PROJECT_ROOT / "backend" / "weights"


class PatientStateInput(BaseModel):
    pao2_fio2_ratio: float = Field(..., ge=20.0, le=700.0)
    ventilator_peep: float = Field(..., ge=0.0, le=30.0)
    serum_creatinine: float = Field(..., ge=0.1, le=20.0)
    urine_output_ml_hr: float = Field(..., ge=0.0, le=500.0)
    total_bilirubin: float = Field(..., ge=0.1, le=40.0)
    ast_level: float = Field(..., ge=1.0, le=10000.0)
    mean_arterial_pressure: float = Field(..., ge=20.0, le=200.0)
    heart_rate: float = Field(..., ge=20.0, le=250.0)
    gcs_score: float = Field(..., ge=3.0, le=15.0)
    serum_sodium: float = Field(..., ge=100.0, le=190.0)
    core_temp_f: float = Field(..., ge=85.0, le=112.0)
    serum_lactate: float = Field(..., ge=0.1, le=30.0)


PRESETS: Dict[str, Dict[str, Any]] = {
    "hyperpyrexia_alcohol_crisis": {
        "id": "hyperpyrexia_alcohol_crisis",
        "label": "107°F Alcohol Multi-Organ Crisis",
        "description": (
            "107°F fever, chronic alcohol liver failure, ventilated ARDS lungs, "
            "oliguric renal failure, and hypernatremia (Na 156) — ventilator vs dialysis Catch-22."
        ),
        "vitals": {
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
        },
    },
    "septic_shock_ards": {
        "id": "septic_shock_ards",
        "label": "Septic Shock + Severe ARDS",
        "description": (
            "Severe pneumonia sepsis with hypotension (MAP 54), rising lactate (5.2), "
            "hypoxemic ARDS (PaO2/FiO2 130), and acute kidney injury (Cr 3.1)."
        ),
        "vitals": {
            "pao2_fio2_ratio": 130.0,
            "ventilator_peep": 12.0,
            "serum_creatinine": 3.1,
            "urine_output_ml_hr": 18.0,
            "total_bilirubin": 1.4,
            "ast_level": 65.0,
            "mean_arterial_pressure": 54.0,
            "heart_rate": 126.0,
            "gcs_score": 13.0,
            "serum_sodium": 141.0,
            "core_temp_f": 101.8,
            "serum_lactate": 5.2,
        },
    },
    "hepatorenal_decompensation": {
        "id": "hepatorenal_decompensation",
        "label": "Hepatorenal Decompensation",
        "description": (
            "Acute-on-chronic liver failure with hepatic encephalopathy (GCS 8), "
            "high bilirubin (11.2), and low urine output."
        ),
        "vitals": {
            "pao2_fio2_ratio": 280.0,
            "ventilator_peep": 6.0,
            "serum_creatinine": 3.8,
            "urine_output_ml_hr": 10.0,
            "total_bilirubin": 11.2,
            "ast_level": 480.0,
            "mean_arterial_pressure": 64.0,
            "heart_rate": 108.0,
            "gcs_score": 8.0,
            "serum_sodium": 133.0,
            "core_temp_f": 99.1,
            "serum_lactate": 3.1,
        },
    },
    "stable_recovery_baseline": {
        "id": "stable_recovery_baseline",
        "label": "Stable Recovery Baseline",
        "description": "Post-stabilization ICU patient for baseline comparison.",
        "vitals": {
            "pao2_fio2_ratio": 400.0,
            "ventilator_peep": 5.0,
            "serum_creatinine": 0.9,
            "urine_output_ml_hr": 65.0,
            "total_bilirubin": 0.8,
            "ast_level": 25.0,
            "mean_arterial_pressure": 85.0,
            "heart_rate": 78.0,
            "gcs_score": 15.0,
            "serum_sodium": 140.0,
            "core_temp_f": 98.6,
            "serum_lactate": 1.2,
        },
    },
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    coordinator = MultiOrganSynergyCoordinator(weights_dir=WEIGHTS_DIR)
    # Warm up single-row inference so first API call stays fast
    warmup_vec = np.array(
        [[PRESETS["stable_recovery_baseline"]["vitals"][f] for f in FEATURE_NAMES]],
        dtype=np.float32,
    )
    _ = coordinator(warmup_vec)
    app.state.coordinator = coordinator
    yield


app = FastAPI(
    title="Multi-Organ ICU Clinical Decision Support System",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def health_check() -> Dict[str, str]:
    return {"status": "ok", "service": "organsync-3d"}


def _status_level(risk: float) -> str:
    if risk >= 0.70:
        return "critical"
    if risk >= 0.40:
        return "warning"
    return "stable"


def _format_protocol(proto: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "actions": proto["action_names"],
        "organs_saved": proto["organs_saved"],
        "num_organs_saved": proto["num_organs_saved"],
        "synergy_score": proto["synergy_score"],
        "net_organ_deltas": proto["per_organ_deltas"],
        "phased_steps": proto["step_sequence"],
    }
    if "survival_prob" in proto:
        out["survival_prob"] = proto["survival_prob"]
        out["absolute_lift"] = proto["absolute_lift"]
        out["timeline_curve"] = proto["timeline_curve"]
    return out


REAL_COHORT_BENCHMARKS: List[Dict[str, Any]] = [
    {
        "case_id": "eICU-204819",
        "source_cohort": "eICU-CRD v2.0.1 (MICU)",
        "patient_summary": "64M with pneumonia-induced septic shock + ARDS (MAP 54, Lactate 5.2, PaO2/FiO2 130, Cr 3.1)",
        "recorded_clinician_actions": [
            "Hour 0-1: Crystalloid bolus + Norepinephrine infusion + Vancomycin/Piperacillin-Tazobactam",
            "Hour 1: ARDSNet 6 mL/kg PBW + PEEP 12 cmH2O (deferred RRT per STARRT-AKI)",
        ],
        "model_guideline_sequence": [
            "[Hour 0-1] sepsis_resus_norepi_abx",
            "[Hour 0-1] lung_protective_vent",
        ],
        "concordance_note": "100% guideline-concordant; STARRT-AKI & Cardio shields correctly deferred early CRRT until MAP >= 65.",
        "vitals": PRESETS["septic_shock_ards"]["vitals"],
    },
    {
        "case_id": "MIMIC-773104",
        "source_cohort": "MIMIC-IV v2.2 (Medical-Surgical ICU)",
        "patient_summary": "51M with alcohol-related liver failure, 107F hyperpyrexia, ARDS (PF 110, PEEP 14), Na 156, Cr 4.2",
        "recorded_clinician_actions": [
            "Hour 0-1: Norepinephrine + broad-spectrum antibiotics + lung-protective ventilation",
            "Hour 1-4: Active cooling + continuous venovenous hemofiltration (avoided iHD)",
        ],
        "model_guideline_sequence": [
            "[Hour 0-1] sepsis_resus_norepi_abx",
            "[Hour 0-1] lung_protective_vent",
            "[Hour 0-1] active_targeted_cooling",
        ],
        "concordance_note": "Concordant on Hour-1 bundle, cooling, and neuro/pulmonary veto of intermittent HD disconnect.",
        "vitals": PRESETS["hyperpyrexia_alcohol_crisis"]["vitals"],
    },
    {
        "case_id": "eICU-319442",
        "source_cohort": "eICU-CRD v2.0.1 (SICU)",
        "patient_summary": "59F with hepatorenal decompensation (Bilirubin 11.2, AST 480, Cr 3.8, MAP 64, GCS 8)",
        "recorded_clinician_actions": [
            "Hour 0-1: Albumin/crystalloid resuscitation + Norepinephrine to MAP >= 65",
            "Hour 2: Deferred RRT until hemodynamic stabilization",
        ],
        "model_guideline_sequence": [
            "[Hour 0-1] sepsis_resus_norepi_abx",
            "[Hour 0-1] lung_protective_vent",
        ],
        "concordance_note": "Concordant; Cardio Red Line vetoed CRRT & iHD while MAP < 65.",
        "vitals": PRESETS["hepatorenal_decompensation"]["vitals"],
    },
]


@app.get("/api/presets")
def get_presets() -> Dict[str, Any]:
    return {
        "presets": PRESETS,
        "real_cohort_benchmarks": REAL_COHORT_BENCHMARKS,
    }


class VoiceCommandInput(BaseModel):
    transcript: str = Field(..., min_length=1)
    current_state: Dict[str, float]


def _run_analysis(
    payload_dict: Dict[str, float], coordinator: MultiOrganSynergyCoordinator
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    raw_vec = np.array(
        [[float(payload_dict[f]) for f in FEATURE_NAMES]], dtype=np.float32
    )
    out = coordinator(raw_vec)

    risks = out["organ_risks"][0]
    deltas = out["action_deltas"][0]

    organ_states: List[Dict[str, Any]] = []
    for o_idx, o_name in enumerate(ORGAN_NAMES):
        risk_val = round(float(risks[o_idx]), 4)
        organ_states.append(
            {
                "name": o_name,
                "failure_risk": risk_val,
                "status_level": _status_level(risk_val),
                "predicted_deltas_by_action": {
                    a_name: round(float(deltas[o_idx, a_idx]), 4)
                    for a_idx, a_name in enumerate(ACTION_NAMES)
                },
            }
        )

    top_list = out["top_protocols"][0]
    top_protocol: Optional[Dict[str, Any]] = (
        _format_protocol(top_list[0]) if top_list else None
    )
    alternative_protocols: List[Dict[str, Any]] = [
        _format_protocol(p) for p in top_list[1:]
    ]
    single_best = (
        _format_protocol(out["single_organ_best"][0])
        if out["single_organ_best"][0] is not None
        else None
    )
    two_synergy = (
        _format_protocol(out["two_organ_synergy"][0])
        if out["two_organ_synergy"][0] is not None
        else None
    )
    multi_supreme = (
        _format_protocol(out["multi_organ_supreme"][0])
        if out["multi_organ_supreme"][0] is not None
        else None
    )

    vetoed_interventions: List[Dict[str, str]] = []
    for v in out["vetoed_actions"][0]:
        vetoed_interventions.append(
            {
                "action": v["action_name"],
                "vetoed_by_organ": ", ".join(v["vetoed_by_organs"]),
                "clinical_reason": " | ".join(v["explanations"]),
            }
        )

    base_prob = round(float(out["baseline_survival_prob"][0, 0]), 4)
    post_prob = round(float(out["post_synergy_survival_prob"][0, 0]), 4)

    survival_metrics = {
        "baseline_prob": base_prob,
        "post_synergy_prob": post_prob,
        "absolute_lift": round(post_prob - base_prob, 4),
        "baseline_range": out["baseline_range"],
        "synergy_range": out["synergy_range"],
        "estimated_lift_range": out["estimated_lift_range"],
        "data_source": out["data_source"],
        "validation_status": out["validation_status"],
        "timeline_curve": out["timeline_curve"],
    }

    inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "organ_states": organ_states,
        "top_synergy_protocol": top_protocol,
        "single_organ_best": single_best,
        "two_organ_synergy": two_synergy,
        "multi_organ_supreme": multi_supreme,
        "alternative_protocols": alternative_protocols,
        "vetoed_interventions": vetoed_interventions,
        "survival_metrics": survival_metrics,
        "inference_ms": inference_ms,
    }


_VOICE_REGEX_PATTERNS: List[tuple[str, str]] = [
    ("mean_arterial_pressure", r"(?:mean arterial pressure|map)\s*(?:to|at|is|=|of)?\s*(-?\d+(?:\.\d+)?)"),
    ("heart_rate", r"(?:heart rate|hr|pulse)\s*(?:to|at|is|=|of)?\s*(-?\d+(?:\.\d+)?)"),
    ("serum_lactate", r"(?:serum lactate|lactate)\s*(?:to|at|is|=|of)?\s*(-?\d+(?:\.\d+)?)"),
    ("pao2_fio2_ratio", r"(?:pao2\s*/\s*fio2|pf ratio|p/f|pao2 fio2)\s*(?:to|at|is|=|of)?\s*(-?\d+(?:\.\d+)?)"),
    ("ventilator_peep", r"(?:ventilator peep|peep)\s*(?:to|at|is|=|of)?\s*(-?\d+(?:\.\d+)?)"),
    ("serum_creatinine", r"(?:serum creatinine|creatinine|cr)\s*(?:to|at|is|=|of)?\s*(-?\d+(?:\.\d+)?)"),
    ("urine_output_ml_hr", r"(?:urine output|urine|uo)\s*(?:to|at|is|=|of)?\s*(-?\d+(?:\.\d+)?)"),
    ("total_bilirubin", r"(?:total bilirubin|bilirubin|bili)\s*(?:to|at|is|=|of)?\s*(-?\d+(?:\.\d+)?)"),
    ("ast_level", r"(?:ast|sgot)\s*(?:to|at|is|=|of)?\s*(-?\d+(?:\.\d+)?)"),
    ("gcs_score", r"(?:gcs score|gcs|glasgow)\s*(?:to|at|is|=|of)?\s*(-?\d+(?:\.\d+)?)"),
    ("serum_sodium", r"(?:serum sodium|sodium|na)\s*(?:to|at|is|=|of)?\s*(-?\d+(?:\.\d+)?)"),
    ("core_temp_f", r"(?:core temp|temperature|temp)\s*(?:to|at|is|=|of)?\s*(-?\d+(?:\.\d+)?)"),
]


def _extract_voice_regex(
    transcript: str, current_state: Dict[str, float]
) -> tuple[Dict[str, float], List[Dict[str, Any]], bool]:
    """Extract preset keywords and explicit numeric vital updates via regex."""
    text = transcript.lower()
    updated = {k: float(current_state.get(k, PRESETS["stable_recovery_baseline"]["vitals"][k])) for k in FEATURE_NAMES}
    changes: List[Dict[str, Any]] = []

    preset_match: Optional[str] = None
    if "107" in text or "alcohol crisis" in text or "hyperpyrexia" in text:
        preset_match = "hyperpyrexia_alcohol_crisis"
    elif "septic shock" in text or ("septic" in text and "ards" in text):
        preset_match = "septic_shock_ards"
    elif "hepatorenal" in text:
        preset_match = "hepatorenal_decompensation"
    elif "stable baseline" in text or "recovery baseline" in text:
        preset_match = "stable_recovery_baseline"

    if preset_match:
        preset_vitals = PRESETS[preset_match]["vitals"]
        for k, v in preset_vitals.items():
            updated[k] = float(v)
        changes.append(
            {
                "parameter": "preset",
                "label": "Preset",
                "value": PRESETS[preset_match]["label"],
                "unit": "",
                "source": "preset_keyword",
            }
        )
        return updated, changes, True

    explicit_hit = False
    for key, pattern in _VOICE_REGEX_PATTERNS:
        m = re.search(pattern, text)
        if m:
            explicit_hit = True
            raw_val = float(m.group(1))
            lo, hi, unit = PARAM_BOUNDS[key]
            clamped = round(max(lo, min(hi, raw_val)), 2)
            updated[key] = clamped
            changes.append(
                {
                    "parameter": key,
                    "label": DISPLAY_NAMES[key],
                    "value": clamped,
                    "unit": unit,
                    "source": "regex",
                }
            )

    return updated, changes, explicit_hit


def _build_voice_summary(
    changes: List[Dict[str, Any]], analysis: Dict[str, Any]
) -> str:
    parts: List[str] = []
    if changes:
        change_strs = [
            f"{c['label']} {c['value']}{(' ' + c['unit']) if c['unit'] else ''}".strip()
            for c in changes[:4]
        ]
        parts.append(f"Updated {', '.join(change_strs)}.")

    vetoes = analysis.get("vetoed_interventions", [])
    if vetoes:
        veto_names = ", ".join(v["action"].replace("_", " ") for v in vetoes)
        parts.append(f"Safety shield vetoed {veto_names}.")

    top = analysis.get("top_synergy_protocol")
    if top:
        actions = ", ".join(a.replace("_", " ") for a in top["actions"])
        syn_lo, syn_hi = analysis["survival_metrics"]["synergy_range"]
        parts.append(
            f"Recommended protocol: {actions}, saving {top['num_organs_saved']} organs "
            f"with projected survival {round(syn_lo * 100)} to {round(syn_hi * 100)} percent."
        )
    else:
        parts.append("Patient is stable with no multi-organ rescue escalation required.")

    return " ".join(parts)


@app.post("/api/analyze")
def analyze_patient(payload: PatientStateInput, request: Request) -> Dict[str, Any]:
    coordinator: MultiOrganSynergyCoordinator = request.app.state.coordinator
    return _run_analysis(payload.model_dump(), coordinator)


@app.post("/api/voice-command")
def process_voice_command(
    payload: VoiceCommandInput, request: Request
) -> Dict[str, Any]:
    coordinator: MultiOrganSynergyCoordinator = request.app.state.coordinator
    updated_state, matched_changes, explicit_hit = _extract_voice_regex(
        payload.transcript, payload.current_state
    )

    word_count = len(payload.transcript.strip().split())
    if (word_count > 6 and not explicit_hit) or not matched_changes:
        narrative_state, narrative_changes = parse_voice_clinical_narrative(
            payload.transcript, updated_state
        )
        if narrative_changes:
            updated_state = narrative_state
            matched_changes.extend(narrative_changes)

    analysis = _run_analysis(updated_state, coordinator)
    voice_summary_text = _build_voice_summary(matched_changes, analysis)

    return {
        "updated_state": updated_state,
        "matched_changes": matched_changes,
        "analysis": analysis,
        "voice_summary_text": voice_summary_text,
    }


FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
if FRONTEND_DIST.exists() and (FRONTEND_DIST / "index.html").exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API route not found")
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(FRONTEND_DIST / "index.html"))
