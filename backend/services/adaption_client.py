"""
Adaption AI client with deterministic clinical keyword fallback for parsing
multi-symptom spoken ICU narratives into targeted vital/lab updates.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Tuple

import requests

# Parameter bounds matching PatientStateInput
PARAM_BOUNDS: Dict[str, Tuple[float, float, str]] = {
    "pao2_fio2_ratio": (20.0, 700.0, "mmHg"),
    "ventilator_peep": (0.0, 30.0, "cmH2O"),
    "serum_creatinine": (0.1, 20.0, "mg/dL"),
    "urine_output_ml_hr": (0.0, 500.0, "mL/hr"),
    "total_bilirubin": (0.1, 40.0, "mg/dL"),
    "ast_level": (1.0, 10000.0, "U/L"),
    "mean_arterial_pressure": (20.0, 200.0, "mmHg"),
    "heart_rate": (20.0, 250.0, "bpm"),
    "gcs_score": (3.0, 15.0, "pts"),
    "serum_sodium": (100.0, 190.0, "mEq/L"),
    "core_temp_f": (85.0, 112.0, "°F"),
    "serum_lactate": (0.1, 30.0, "mmol/L"),
}

DISPLAY_NAMES: Dict[str, str] = {
    "pao2_fio2_ratio": "PaO2/FiO2",
    "ventilator_peep": "PEEP",
    "serum_creatinine": "Creatinine",
    "urine_output_ml_hr": "Urine Output",
    "total_bilirubin": "Bilirubin",
    "ast_level": "AST",
    "mean_arterial_pressure": "MAP",
    "heart_rate": "Heart Rate",
    "gcs_score": "GCS",
    "serum_sodium": "Sodium",
    "core_temp_f": "Temp",
    "serum_lactate": "Lactate",
}


def _clamp_param(key: str, val: float) -> float:
    lo, hi, _ = PARAM_BOUNDS[key]
    return round(float(max(lo, min(hi, val))), 2)


def _deterministic_clinical_fallback(
    transcript: str, current_state: Dict[str, float]
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    """Extract implied physiological changes from multi-symptom clinical narrative."""
    text = transcript.lower()
    updated = dict(current_state)
    changes: List[Dict[str, Any]] = []

    def _apply(key: str, val: float, reason: str) -> None:
        clamped = _clamp_param(key, val)
        if updated.get(key) != clamped:
            updated[key] = clamped
            _, _, unit = PARAM_BOUNDS[key]
            changes.append(
                {
                    "parameter": key,
                    "label": DISPLAY_NAMES[key],
                    "value": clamped,
                    "unit": unit,
                    "source": reason,
                }
            )

    if any(k in text for k in ("hypotens", "low blood pressure", "shock", "pressure dropping")):
        _apply("mean_arterial_pressure", 54.0, "narrative:hypotension")
    elif any(k in text for k in ("normotens", "pressure stabilized", "map recovered")):
        _apply("mean_arterial_pressure", 76.0, "narrative:normotension")

    if any(k in text for k in ("hyperpyrexia", "high fever", "burning up", "severe fever")):
        _apply("core_temp_f", 105.5, "narrative:hyperpyrexia")
    elif "fever" in text or "febrile" in text:
        _apply("core_temp_f", 103.2, "narrative:fever")
    elif any(k in text for k in ("afebrile", "cooled", "normothermic")):
        _apply("core_temp_f", 98.6, "narrative:normothermia")

    if any(k in text for k in ("hypox", "ards", "low oxygen", "desaturat", "respiratory failure")):
        _apply("pao2_fio2_ratio", 125.0, "narrative:hypoxemia")
        _apply("ventilator_peep", 14.0, "narrative:ards_peep")

    if any(k in text for k in ("tachycard", "racing heart", "fast heart")):
        _apply("heart_rate", 132.0, "narrative:tachycardia")

    if any(k in text for k in ("lactic acidosis", "high lactate", "elevated lactate")):
        _apply("serum_lactate", 4.9, "narrative:lactic_acidosis")

    if any(k in text for k in ("oligur", "anur", "low urine", "renal failure", "kidney injury", "aki")):
        _apply("urine_output_ml_hr", 12.0, "narrative:oliguria")
        _apply("serum_creatinine", max(float(updated.get("serum_creatinine", 1.0)), 3.6), "narrative:aki")

    if any(k in text for k in ("jaundice", "liver failure", "hepatic failure", "high bilirubin")):
        _apply("total_bilirubin", 8.4, "narrative:hepatic")
        _apply("ast_level", 520.0, "narrative:hepatic_ast")

    if any(k in text for k in ("hypernatremia", "high sodium")):
        _apply("serum_sodium", 155.0, "narrative:hypernatremia")

    if any(k in text for k in ("coma", "unresponsive", "encephalopath", "obtunded")):
        _apply("gcs_score", 8.0, "narrative:encephalopathy")
    elif any(k in text for k in ("alert", "oriented", "awake")):
        _apply("gcs_score", 15.0, "narrative:alert")

    return updated, changes


def parse_voice_clinical_narrative(
    transcript: str, current_state: Dict[str, float]
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    """
    Use Adaption AI (when ADAPTION_API_KEY is configured) to map spoken
    clinical narrative into partial state updates, falling back cleanly to
    deterministic clinical keyword extraction.
    """
    api_key = os.getenv("ADAPTION_API_KEY", "").strip()
    if not api_key:
        return _deterministic_clinical_fallback(transcript, current_state)

    api_url = os.getenv(
        "ADAPTION_API_URL", "https://api.adaption.ai/v1/chat/completions"
    )
    model = os.getenv("ADAPTION_MODEL", "adaption-clinical-1")

    system_prompt = (
        "You are an ICU clinical parameter extractor. Given a clinician's spoken "
        "transcript and the current 12-parameter JSON state, return ONLY a JSON object "
        "containing the subset of parameters among "
        f"{list(PARAM_BOUNDS.keys())} that should be updated. Omit unchanged parameters."
    )

    try:
        resp = requests.post(
            api_url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": json.dumps(
                            {"transcript": transcript, "current_state": current_state}
                        ),
                    },
                ],
                "temperature": 0.0,
            },
            timeout=4,
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        match = re.search(r"\{.*\}", content, re.DOTALL)
        if match:
            parsed = json.loads(match.group(0))
            updated = dict(current_state)
            changes: List[Dict[str, Any]] = []
            for k, v in parsed.items():
                if k in PARAM_BOUNDS and isinstance(v, (int, float)):
                    clamped = _clamp_param(k, float(v))
                    updated[k] = clamped
                    _, _, unit = PARAM_BOUNDS[k]
                    changes.append(
                        {
                            "parameter": k,
                            "label": DISPLAY_NAMES[k],
                            "value": clamped,
                            "unit": unit,
                            "source": "adaption_ai",
                        }
                    )
            if changes:
                return updated, changes
    except Exception:
        pass

    return _deterministic_clinical_fallback(transcript, current_state)
