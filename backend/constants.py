"""Shared clinical feature, intervention, and organ constants (zero heavy deps)."""

from typing import List

FEATURE_NAMES: List[str] = [
    "pao2_fio2_ratio",        # [0] normal ~400, critical <150
    "ventilator_peep",        # [1] cmH2O, normal 5, high 14-20
    "serum_creatinine",       # [2] mg/dL, normal 0.9, critical >3.5
    "urine_output_ml_hr",     # [3] mL/hr, normal 60, critical <15
    "total_bilirubin",        # [4] mg/dL, normal 0.8, critical >6.0
    "ast_level",              # [5] U/L, normal 25, critical >500
    "mean_arterial_pressure", # [6] mmHg, normal 85, critical <60
    "heart_rate",             # [7] bpm, normal 78, critical >130
    "gcs_score",              # [8] 3 to 15, normal 15, coma <=8
    "serum_sodium",           # [9] mEq/L, normal 140, hypernatremia >152
    "core_temp_f",            # [10] Fahrenheit, normal 98.6, hyperpyrexia >=105
    "serum_lactate",          # [11] mmol/L, normal 1.2, critical >4.0
]

ACTION_NAMES: List[str] = [
    "sepsis_resus_norepi_abx",      # [0] Phase 1: Balanced Crystalloids + Norepinephrine + Abx
    "lung_protective_vent",         # [1] Phase 1: ARDSNet Low Tidal Volume + PEEP Titration
    "active_targeted_cooling",      # [2] Phase 1: Targeted Temperature Management for Temp >= 103 F
    "gated_bedside_crrt",           # [3] Phase 2: Low-Flow Bedside CRRT (gated behind MAP >= 65)
    "intermittent_hd_disconnect",   # [4] Unstable Intermittent Hemodialysis with circuit disconnect
]

ORGAN_NAMES: List[str] = [
    "pulmonary",
    "renal",
    "hepatic",
    "cardio",
    "neuro",
]
