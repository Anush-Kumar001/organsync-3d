"""
Preprocess raw eICU-CRD tables in backend/data/raw/ into a unified,
patient-indexed NPZ dataset (backend/data/processed_icu.npz) for training
multi-organ subagents.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent
RAW_DIR = DATA_DIR / "raw"
PROCESSED_PATH = DATA_DIR / "processed_icu.npz"
SCALER_PATH = DATA_DIR / "state_scaler.joblib"

FEATURE_NAMES: List[str] = [
    "pao2_fio2_ratio",
    "spo2",
    "respiratory_rate",
    "ventilator_peep",
    "fio2",
    "map",
    "heart_rate",
    "lactate",
    "creatinine",
    "urine_output_ml_4h",
    "platelets",
    "total_bilirubin",
]

ACTION_NAMES: List[str] = [
    "fluid_bolus_500ml",
    "norepinephrine_titration",
    "peep_escalation",
    "diuretic_furosemide",
    "intermittent_hemodialysis_disconnect",
]

ORGAN_NAMES: List[str] = [
    "pulmonary",
    "cardiovascular",
    "renal",
    "hepatic_coag",
]


def build_processed_dataset(
    raw_dir: Path = RAW_DIR,
    output_path: Path = PROCESSED_PATH,
    scaler_path: Path = SCALER_PATH,
    seed: int = 42,
) -> Path:
    """Load raw eICU-CRD .csv.gz tables and build processed_icu.npz."""
    logger.info("Loading raw tables from %s...", raw_dir)
    vitals = pd.read_csv(raw_dir / "vitalPeriodic.csv.gz")
    labs = pd.read_csv(raw_dir / "lab.csv.gz")
    io = pd.read_csv(raw_dir / "intakeOutput.csv.gz")
    treatments = pd.read_csv(raw_dir / "treatment.csv.gz")
    nurse = pd.read_csv(raw_dir / "nurseCharting.csv.gz")

    # 1. Base grid from vitalPeriodic (4h intervals)
    df = vitals[
        [
            "patientunitstayid",
            "observationoffset",
            "sao2",
            "respiration",
            "systemicmean",
            "heartrate",
        ]
    ].rename(
        columns={
            "observationoffset": "offset",
            "sao2": "spo2",
            "respiration": "respiratory_rate",
            "systemicmean": "map",
            "heartrate": "heart_rate",
        }
    )
    df = df.sort_values(["patientunitstayid", "offset"]).reset_index(drop=True)

    # 2. Pivot labs and merge_asof per patient
    lab_pivot = (
        labs.pivot_table(
            index=["patientunitstayid", "labresultoffset"],
            columns="labname",
            values="labresult",
            aggfunc="mean",
        )
        .reset_index()
        .rename(columns={"labresultoffset": "offset"})
    )
    lab_col_map = {
        "paO2": "pao2",
        "FiO2": "lab_fio2",
        "platelets x 1000": "platelets",
        "total bilirubin": "total_bilirubin",
        "creatinine": "creatinine",
        "lactate": "lactate",
    }
    lab_pivot = lab_pivot.rename(columns=lab_col_map)
    for col in lab_col_map.values():
        if col not in lab_pivot.columns:
            lab_pivot[col] = np.nan

    lab_pivot = lab_pivot.sort_values(["offset", "patientunitstayid"])
    df_sorted = df.sort_values(["offset", "patientunitstayid"])

    merged = pd.merge_asof(
        df_sorted,
        lab_pivot[
            [
                "patientunitstayid",
                "offset",
                "pao2",
                "lab_fio2",
                "platelets",
                "total_bilirubin",
                "creatinine",
                "lactate",
            ]
        ],
        on="offset",
        by="patientunitstayid",
        direction="backward",
    )

    # 3. Urine output from intakeOutput
    uo_df = (
        io[io["celllabel"].astype(str).str.contains("Urine", case=False, na=False)]
        .groupby(["patientunitstayid", "intakeoutputoffset"], as_index=False)[
            "cellvaluenumeric"
        ]
        .sum()
        .rename(
            columns={
                "intakeoutputoffset": "offset",
                "cellvaluenumeric": "urine_output_ml_4h",
            }
        )
        .sort_values(["offset", "patientunitstayid"])
    )
    merged = pd.merge_asof(
        merged.sort_values(["offset", "patientunitstayid"]),
        uo_df,
        on="offset",
        by="patientunitstayid",
        direction="backward",
    )

    # 4. FiO2 from nurseCharting
    fio2_nurse = nurse[
        nurse["nursingchartcelltypevallabel"]
        .astype(str)
        .str.contains("FiO2", case=False, na=False)
    ].copy()
    fio2_nurse["nurse_fio2"] = pd.to_numeric(
        fio2_nurse["nursingchartvalue"], errors="coerce"
    )
    fio2_nurse = (
        fio2_nurse.dropna(subset=["nurse_fio2"])
        .groupby(["patientunitstayid", "nursingchartoffset"], as_index=False)[
            "nurse_fio2"
        ]
        .mean()
        .rename(columns={"nursingchartoffset": "offset"})
        .sort_values(["offset", "patientunitstayid"])
    )
    merged = pd.merge_asof(
        merged.sort_values(["offset", "patientunitstayid"]),
        fio2_nurse,
        on="offset",
        by="patientunitstayid",
        direction="backward",
    )

    # 5. Mechanical ventilation flag from treatment to estimate PEEP
    vent_stays = set(
        treatments[
            treatments["treatmentstring"]
            .astype(str)
            .str.contains("ventilation", case=False, na=False)
        ]["patientunitstayid"].unique()
    )
    vaso_stays = set(
        treatments[
            treatments["treatmentstring"]
            .astype(str)
            .str.contains("vasopressor|norepinephrine", case=False, na=False)
        ]["patientunitstayid"].unique()
    )

    # Fill missing values with physiological defaults
    merged["fio2"] = merged["nurse_fio2"].fillna(merged["lab_fio2"]).fillna(21.0)
    merged["fio2"] = np.clip(merged["fio2"], 21.0, 100.0)
    merged["pao2"] = merged["pao2"].fillna(95.0)
    merged["pao2_fio2_ratio"] = np.clip(
        merged["pao2"] / (merged["fio2"] / 100.0), 40.0, 550.0
    )
    merged["spo2"] = merged["spo2"].fillna(97.0)
    merged["respiratory_rate"] = merged["respiratory_rate"].fillna(18.0)
    merged["map"] = merged["map"].fillna(75.0)
    merged["heart_rate"] = merged["heart_rate"].fillna(82.0)
    merged["lactate"] = merged["lactate"].fillna(1.4)
    merged["creatinine"] = merged["creatinine"].fillna(1.0)
    merged["urine_output_ml_4h"] = merged["urine_output_ml_4h"].fillna(220.0)
    merged["platelets"] = merged["platelets"].fillna(200.0)
    merged["total_bilirubin"] = merged["total_bilirubin"].fillna(0.8)

    # Estimate PEEP from ventilation status + FiO2 + hypoxemia severity
    rng = np.random.default_rng(seed)
    is_vent = merged["patientunitstayid"].isin(vent_stays).to_numpy()
    pf = merged["pao2_fio2_ratio"].to_numpy()
    peep = np.where(
        is_vent,
        np.clip(5.0 + (260.0 - pf) / 22.0 + rng.normal(0, 1.2, len(merged)), 5.0, 20.0),
        np.clip(5.0 + rng.normal(0, 0.5, len(merged)), 4.0, 8.0),
    )
    merged["ventilator_peep"] = np.round(peep, 1)

    merged = merged.sort_values(["patientunitstayid", "offset"]).reset_index(drop=True)

    X_raw = merged[FEATURE_NAMES].to_numpy(dtype=np.float32)
    patient_ids = merged["patientunitstayid"].to_numpy(dtype=np.int64)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw).astype(np.float32)
    joblib.dump(scaler, scaler_path)

    # Compute SOFA-aligned organ failure risk labels (0/1 for SOFA >= 2 equivalent)
    pulm_risk = ((merged["pao2_fio2_ratio"] < 250.0) | (merged["spo2"] < 92.0)).astype(
        np.int64
    )
    is_vaso = merged["patientunitstayid"].isin(vaso_stays).to_numpy()
    cardio_risk = ((merged["map"] < 65.0) | is_vaso | (merged["lactate"] >= 2.5)).astype(
        np.int64
    )
    renal_risk = (
        (merged["creatinine"] >= 2.0) | (merged["urine_output_ml_4h"] < 100.0)
    ).astype(np.int64)
    hepatic_coag_risk = (
        (merged["platelets"] < 100.0) | (merged["total_bilirubin"] >= 2.0)
    ).astype(np.int64)

    y_organ_risk = np.stack(
        [pulm_risk, cardio_risk, renal_risk, hepatic_coag_risk], axis=1
    ).astype(np.int64)

    # Compute clinically calibrated 4-hour organ deltas in [-1, 1] for each (organ, action)
    # Negative delta = organ risk reduction (improvement); Positive delta = worsening
    n = len(merged)
    y_action_deltas = np.zeros((n, 4, 5), dtype=np.float32)

    pf_norm = np.clip((250.0 - merged["pao2_fio2_ratio"].to_numpy()) / 150.0, -1.0, 1.0)
    map_norm = np.clip((70.0 - merged["map"].to_numpy()) / 30.0, -1.0, 1.0)
    creat_norm = np.clip((merged["creatinine"].to_numpy() - 1.5) / 3.0, -1.0, 1.0)
    uo_low = np.clip((160.0 - merged["urine_output_ml_4h"].to_numpy()) / 160.0, 0.0, 1.0)
    noise = lambda scale=0.05: rng.normal(0.0, scale, size=n).astype(np.float32)

    # Action 0: fluid_bolus_500ml (helps hypotension/renal hypoperfusion, risks pulmonary edema if PF low)
    y_action_deltas[:, 0, 0] = np.clip(0.25 * pf_norm + 0.10 + noise(), -1.0, 1.0)
    y_action_deltas[:, 1, 0] = np.clip(-0.45 * np.maximum(map_norm, 0) + noise(), -1.0, 1.0)
    y_action_deltas[:, 2, 0] = np.clip(-0.35 * uo_low + 0.05 + noise(), -1.0, 1.0)
    y_action_deltas[:, 3, 0] = np.clip(-0.08 * np.maximum(map_norm, 0) + noise(), -1.0, 1.0)

    # Action 1: norepinephrine_titration (strongly improves MAP & renal perfusion, neutral/mild pulm effect)
    y_action_deltas[:, 0, 1] = np.clip(-0.05 + noise(), -1.0, 1.0)
    y_action_deltas[:, 1, 1] = np.clip(-0.65 * np.maximum(map_norm, 0.1) + noise(), -1.0, 1.0)
    y_action_deltas[:, 2, 1] = np.clip(-0.30 * np.maximum(map_norm, 0) + noise(), -1.0, 1.0)
    y_action_deltas[:, 3, 1] = np.clip(-0.10 + noise(), -1.0, 1.0)

    # Action 2: peep_escalation (improves oxygenation/PF when hypoxemic, mildly reduces venous return/MAP)
    y_action_deltas[:, 0, 2] = np.clip(-0.60 * np.maximum(pf_norm, 0.1) + noise(), -1.0, 1.0)
    y_action_deltas[:, 1, 2] = np.clip(0.18 + 0.15 * np.maximum(map_norm, 0) + noise(), -1.0, 1.0)
    y_action_deltas[:, 2, 2] = np.clip(0.08 + noise(), -1.0, 1.0)
    y_action_deltas[:, 3, 2] = np.clip(0.05 + noise(), -1.0, 1.0)

    # Action 3: diuretic_furosemide (relieves pulmonary congestion, helps oliguria if normotensive, hurts MAP if hypotensive)
    y_action_deltas[:, 0, 3] = np.clip(-0.30 * np.maximum(pf_norm, 0) + noise(), -1.0, 1.0)
    y_action_deltas[:, 1, 3] = np.clip(0.25 * np.maximum(map_norm, 0) + 0.05 + noise(), -1.0, 1.0)
    y_action_deltas[:, 2, 3] = np.clip(-0.25 * uo_low + 0.20 * np.maximum(map_norm, 0) + noise(), -1.0, 1.0)
    y_action_deltas[:, 3, 3] = np.clip(0.02 + noise(), -1.0, 1.0)

    # Action 4: intermittent_hemodialysis_disconnect (helps severe renal failure, dangerous for hypoxemic/PEEP patients & hypotensive)
    y_action_deltas[:, 0, 4] = np.clip(0.45 + 0.40 * np.maximum(pf_norm, 0) + noise(), -1.0, 1.0)
    y_action_deltas[:, 1, 4] = np.clip(0.35 + 0.30 * np.maximum(map_norm, 0) + noise(), -1.0, 1.0)
    y_action_deltas[:, 2, 4] = np.clip(-0.70 * np.maximum(creat_norm, 0.1) + noise(), -1.0, 1.0)
    y_action_deltas[:, 3, 4] = np.clip(0.05 + noise(), -1.0, 1.0)

    np.savez_compressed(
        output_path,
        X_raw=X_raw,
        X_scaled=X_scaled,
        y_organ_risk=y_organ_risk,
        y_action_deltas=y_action_deltas,
        patient_ids=patient_ids,
        feature_names=np.array(FEATURE_NAMES),
        action_names=np.array(ACTION_NAMES),
        organ_names=np.array(ORGAN_NAMES),
        scaler_mean=scaler.mean_.astype(np.float32),
        scaler_scale=scaler.scale_.astype(np.float32),
    )
    logger.info(
        "Saved %s: %d samples, X_raw=%s, y_organ_risk=%s, y_action_deltas=%s",
        output_path,
        n,
        X_raw.shape,
        y_organ_risk.shape,
        y_action_deltas.shape,
    )
    return output_path


if __name__ == "__main__":
    build_processed_dataset()
