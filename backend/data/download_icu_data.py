"""
Download PhysioNet eICU-CRD Demo v2.0.1 tables or synthesize a clinically calibrated
3,000-patient ICU cohort following SOFA physiological distributions.
"""

from __future__ import annotations

import argparse
import gzip
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

BASE_URL = "https://physionet.org/files/eicu-crd-demo/2.0.1/"
TABLES: List[str] = [
    "patient.csv.gz",
    "lab.csv.gz",
    "vitalPeriodic.csv.gz",
    "intakeOutput.csv.gz",
    "treatment.csv.gz",
    "nurseCharting.csv.gz",
]

DEFAULT_RAW_DIR = Path(__file__).resolve().parent / "raw"


def download_file_with_retry(
    url: str,
    dest_path: Path,
    max_retries: int = 4,
    backoff_base: float = 2.0,
    timeout: int = 30,
) -> bool:
    """Download a single file with exponential backoff retry logic."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")

    headers = {
        "User-Agent": "MultiOrgan-ICU-CDSS/1.0 (eICU-CRD Demo Downloader)"
    }

    for attempt in range(1, max_retries + 1):
        try:
            logger.info("Downloading %s (attempt %d/%d)...", url, attempt, max_retries)
            with requests.get(url, headers=headers, stream=True, timeout=timeout) as resp:
                if resp.status_code == 429 or 500 <= resp.status_code < 600:
                    raise requests.HTTPError(
                        f"Transient HTTP {resp.status_code} for {url}", response=resp
                    )
                resp.raise_for_status()

                with open(tmp_path, "wb") as fh:
                    for chunk in resp.iter_content(chunk_size=65536):
                        if chunk:
                            fh.write(chunk)

            # Verify valid gzip stream before finalizing
            with gzip.open(tmp_path, "rb") as gz:
                gz.read(256)

            tmp_path.replace(dest_path)
            size_kb = dest_path.stat().st_size / 1024.0
            logger.info("Saved %s (%.1f KB)", dest_path.name, size_kb)
            return True

        except (requests.RequestException, OSError, EOFError) as exc:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if attempt < max_retries:
                sleep_s = backoff_base ** (attempt - 1)
                logger.warning(
                    "Download failed for %s: %s. Retrying in %.1fs...",
                    dest_path.name,
                    exc,
                    sleep_s,
                )
                time.sleep(sleep_s)
            else:
                logger.error(
                    "Exhausted %d retries for %s: %s",
                    max_retries,
                    dest_path.name,
                    exc,
                )
    return False


def download_eicu_demo(
    raw_dir: Path,
    max_retries: int = 4,
    timeout: int = 30,
    overwrite: bool = False,
) -> bool:
    """Download all required eICU-CRD Demo v2.0.1 tables. Returns True if all succeed."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    all_ok = True
    for table in TABLES:
        dest = raw_dir / table
        if dest.exists() and dest.stat().st_size > 0 and not overwrite:
            logger.info("Already exists, skipping: %s", dest.name)
            continue
        ok = download_file_with_retry(
            url=f"{BASE_URL}{table}",
            dest_path=dest,
            max_retries=max_retries,
            timeout=timeout,
        )
        if not ok:
            all_ok = False
            break
    return all_ok


def generate_realistic_cohort(
    raw_dir: Path,
    n_patients: int = 3000,
    seed: int = 42,
) -> None:
    """
    Synthesize `n_patients` clinically calibrated ICU patient trajectories
    following SOFA physiological distributions in eICU-CRD v2.0.1 table schemas.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    logger.info(
        "Synthesizing %d clinically calibrated ICU patient trajectories into %s...",
        n_patients,
        raw_dir,
    )

    # Severity phenotypes:
    # 0: Low acuity / post-op (40%)
    # 1: Moderate single-organ dysfunction (32%)
    # 2: Severe sepsis / dual-organ dysfunction (18%)
    # 3: Septic shock / MODS (10%)
    phenotypes = rng.choice([0, 1, 2, 3], size=n_patients, p=[0.40, 0.32, 0.18, 0.10])
    stay_ids = np.arange(100001, 100001 + n_patients)

    # Stay durations: 24h to 72h sampled at 4-hour intervals (7 to 19 timepoints)
    stay_hours = rng.integers(24, 73, size=n_patients)
    unit_types = rng.choice(
        ["Med-Surg ICU", "MICU", "SICU", "Cardiac ICU", "Neuro ICU"],
        size=n_patients,
        p=[0.35, 0.25, 0.15, 0.15, 0.10],
    )
    genders = rng.choice(["Male", "Female"], size=n_patients, p=[0.55, 0.45])
    ages_num = np.clip(rng.normal(63, 15, size=n_patients), 18, 89).astype(int)
    ages = ["> 89" if a >= 89 else str(a) for a in ages_num]
    ethnicities = rng.choice(
        ["Caucasian", "African American", "Hispanic", "Asian", "Other/Unknown"],
        size=n_patients,
        p=[0.70, 0.12, 0.08, 0.04, 0.06],
    )
    weights = np.round(np.clip(rng.normal(81.0, 18.0, size=n_patients), 42.0, 165.0), 1)
    heights = np.round(np.clip(rng.normal(170.0, 10.0, size=n_patients), 145.0, 200.0), 1)

    # Mortality correlated with phenotype
    mort_probs = np.array([0.02, 0.08, 0.22, 0.48])[phenotypes]
    expired = rng.random(n_patients) < mort_probs
    discharge_status = np.where(expired, "Expired", "Alive")
    discharge_loc = np.where(expired, "Death", "Floor")

    patient_df = pd.DataFrame(
        {
            "patientunitstayid": stay_ids,
            "patienthealthsystemstayid": stay_ids + 500000,
            "gender": genders,
            "age": ages,
            "ethnicity": ethnicities,
            "hospitalid": rng.integers(50, 450, size=n_patients),
            "wardid": rng.integers(100, 900, size=n_patients),
            "apacheadmissiondx": np.where(
                phenotypes >= 2,
                "Sepsis, pulmonary",
                rng.choice(["CABG", "Respiratory failure", "CHF", "GI bleed", "Stroke"], size=n_patients),
            ),
            "admissionheight": heights,
            "hospitaladmitoffset": -rng.integers(30, 720, size=n_patients),
            "hospitaladmitsource": "Emergency Department",
            "hospitaldischargeyear": 2015,
            "hospitaldischargelocation": discharge_loc,
            "hospitaldischargestatus": discharge_status,
            "unittype": unit_types,
            "unitadmitsource": "Emergency Department",
            "unitvisitnumber": 1,
            "unitstaytype": "admit",
            "admissionweight": weights,
            "dischargeweight": np.round(weights + rng.normal(0.5, 2.0, size=n_patients), 1),
            "unitdischargeoffset": stay_hours * 60,
            "unitdischargelocation": discharge_loc,
            "unitdischargestatus": discharge_status,
            "uniquepid": [f"002-{10000 + i}" for i in range(n_patients)],
        }
    )

    # Build time-series records per patient
    vital_rows: List[Dict] = []
    lab_rows: List[Dict] = []
    io_rows: List[Dict] = []
    treat_rows: List[Dict] = []
    nurse_rows: List[Dict] = []

    vital_id = 1
    lab_id = 1
    io_id = 1
    treat_id = 1
    nurse_id = 1

    # Phenotype baseline parameters (mean, std) calibrated to SOFA strata
    pao2_fio2_params = [(380, 50), (260, 55), (175, 45), (110, 35)]
    plt_params = [(230, 55), (145, 40), (95, 30), (55, 25)]
    bili_params = [(0.7, 0.3), (1.3, 0.5), (2.4, 0.9), (4.8, 2.2)]
    map_params = [(84, 9), (74, 9), (65, 8), (58, 8)]
    creat_params = [(0.9, 0.2), (1.4, 0.4), (2.2, 0.7), (3.6, 1.2)]
    gcs_params = [(14.7, 0.6), (13.2, 1.5), (10.5, 2.2), (7.5, 2.5)]
    uo_4h_params = [(280, 70), (190, 55), (120, 45), (65, 35)]

    for idx in range(n_patients):
        sid = int(stay_ids[idx])
        p = int(phenotypes[idx])
        max_h = int(stay_hours[idx])
        offsets = list(range(0, max_h * 60 + 1, 240))  # every 4h

        # Patient-level drift (improving vs deteriorating)
        deteriorating = bool(expired[idx]) or (p >= 2 and rng.random() < 0.45)
        drift_dir = -1.0 if deteriorating else 1.0

        base_pf = float(np.clip(rng.normal(*pao2_fio2_params[p]), 55, 500))
        base_plt = float(np.clip(rng.normal(*plt_params[p]), 12, 480))
        base_bili = float(np.clip(rng.normal(*bili_params[p]), 0.2, 18.0))
        base_map = float(np.clip(rng.normal(*map_params[p]), 40, 120))
        base_creat = float(np.clip(rng.normal(*creat_params[p]), 0.4, 9.5))
        base_gcs = float(np.clip(rng.normal(*gcs_params[p]), 3, 15))
        base_uo = float(np.clip(rng.normal(*uo_4h_params[p]), 5, 600))

        vasopressor_active = p >= 2 and (base_map < 68 or rng.random() < 0.6)
        vent_active = base_pf < 220 or p == 3

        for step_i, off in enumerate(offsets):
            prog = step_i / max(1, len(offsets) - 1)

            # Vitals (every 4h)
            map_val = float(np.clip(base_map + drift_dir * prog * 6.0 + rng.normal(0, 4.0), 38, 130))
            sbp = float(np.clip(map_val * 1.42 + rng.normal(0, 6.0), 65, 210))
            dbp = float(np.clip((3.0 * map_val - sbp) / 2.0, 30, 120))
            hr = float(np.clip(78 + p * 11 - drift_dir * prog * 5.0 + rng.normal(0, 8.0), 42, 165))
            rr = float(np.clip(16 + p * 3.5 + rng.normal(0, 2.5), 8, 42))
            spo2 = float(np.clip(98 - p * 2.0 + drift_dir * prog * 1.5 + rng.normal(0, 1.5), 72, 100))
            temp = float(np.clip(36.9 + (0.7 if p >= 2 else 0.1) + rng.normal(0, 0.4), 34.5, 40.5))

            vital_rows.append(
                {
                    "vitalperiodicid": vital_id,
                    "patientunitstayid": sid,
                    "observationoffset": off,
                    "temperature": round(temp, 1),
                    "sao2": round(spo2, 1),
                    "heartrate": round(hr, 0),
                    "respiration": round(rr, 0),
                    "cvp": round(float(np.clip(8 + p * 2 + rng.normal(0, 2), 1, 25)), 1),
                    "etco2": round(float(np.clip(36 - p * 1.5 + rng.normal(0, 3), 18, 60)), 1),
                    "systemicsystolic": round(sbp, 0),
                    "systemicdiastolic": round(dbp, 0),
                    "systemicmean": round(map_val, 0),
                    "pasystolic": np.nan,
                    "padiastolic": np.nan,
                    "pamean": np.nan,
                    "st1": 0.0,
                    "st2": 0.0,
                    "st3": 0.0,
                    "icp": np.nan,
                }
            )
            vital_id += 1

            # Nurse charting (GCS & FiO2 every 4h)
            gcs = int(np.clip(round(base_gcs + drift_dir * prog * 1.5 + rng.normal(0, 0.6)), 3, 15))
            fio2 = float(np.clip(21 + p * 18 + (15 if vent_active else 0) + rng.normal(0, 5), 21, 100))
            nurse_rows.append(
                {
                    "nursingchartid": nurse_id,
                    "patientunitstayid": sid,
                    "nursingchartoffset": off,
                    "nursingchartentryoffset": off,
                    "nursingchartcelltypecat": "Scores",
                    "nursingchartcelltypevallabel": "Glasgow coma score",
                    "nursingchartcelltypevalname": "GCS Total",
                    "nursingchartvalue": str(gcs),
                }
            )
            nurse_id += 1
            nurse_rows.append(
                {
                    "nursingchartid": nurse_id,
                    "patientunitstayid": sid,
                    "nursingchartoffset": off,
                    "nursingchartentryoffset": off,
                    "nursingchartcelltypecat": "Respiratory",
                    "nursingchartcelltypevallabel": "FiO2",
                    "nursingchartcelltypevalname": "FiO2",
                    "nursingchartvalue": str(round(fio2, 0)),
                }
            )
            nurse_id += 1

            # Intake/Output (every 4h)
            uo_4h = float(np.clip(base_uo + drift_dir * prog * 35.0 + rng.normal(0, 25.0), 0, 800))
            intake_4h = float(np.clip(220 + p * 90 + rng.normal(0, 40), 50, 1200))
            io_rows.append(
                {
                    "intakeoutputid": io_id,
                    "patientunitstayid": sid,
                    "intakeoutputoffset": off,
                    "intaketotal": round(intake_4h, 1),
                    "outputtotal": round(uo_4h, 1),
                    "dialysistotal": 0.0,
                    "nettotal": round(intake_4h - uo_4h, 1),
                    "intakeoutputentryoffset": off,
                    "cellpath": "flowsheet|Flowsheet Cell Labels|I&O|Output (ml)|Urine",
                    "celllabel": "Urine",
                    "cellvaluenumeric": round(uo_4h, 1),
                    "cellvaluetext": str(round(uo_4h, 1)),
                }
            )
            io_id += 1

            # Labs (every 8h)
            if step_i % 2 == 0:
                pf_val = float(np.clip(base_pf + drift_dir * prog * 30.0 + rng.normal(0, 18.0), 50, 520))
                pao2_val = float(np.clip(pf_val * (fio2 / 100.0), 40, 320))
                plt_val = float(np.clip(base_plt + drift_dir * prog * 20.0 + rng.normal(0, 10.0), 8, 520))
                bili_val = float(np.clip(base_bili - drift_dir * prog * 0.4 + rng.normal(0, 0.2), 0.2, 20.0))
                creat_val = float(np.clip(base_creat - drift_dir * prog * 0.35 + rng.normal(0, 0.15), 0.3, 11.0))
                lactate_val = float(np.clip(1.1 + p * 0.9 - drift_dir * prog * 0.5 + rng.normal(0, 0.3), 0.5, 14.0))

                lab_entries = [
                    ("paO2", round(pao2_val, 1), "mm Hg"),
                    ("FiO2", round(fio2, 0), "%"),
                    ("platelets x 1000", round(plt_val, 0), "K/uL"),
                    ("total bilirubin", round(bili_val, 2), "mg/dL"),
                    ("creatinine", round(creat_val, 2), "mg/dL"),
                    ("lactate", round(lactate_val, 2), "mmol/L"),
                ]
                for lname, lval, lunit in lab_entries:
                    lab_rows.append(
                        {
                            "labid": lab_id,
                            "patientunitstayid": sid,
                            "labresultoffset": off,
                            "labtypeid": 1,
                            "labname": lname,
                            "labresult": lval,
                            "labresulttext": str(lval),
                            "labmeasurenamesystem": lunit,
                            "labmeasurenameinterface": lunit,
                            "labresultrevisedoffset": off,
                        }
                    )
                    lab_id += 1

        # Treatments (vasopressors / mechanical ventilation / RRT)
        if vasopressor_active:
            treat_rows.append(
                {
                    "treatmentid": treat_id,
                    "patientunitstayid": sid,
                    "treatmentoffset": 60,
                    "treatmentstring": "cardiovascular|shock|vasopressors|norepinephrine",
                    "activeupondischarge": bool(expired[idx]),
                }
            )
            treat_id += 1
        if vent_active:
            treat_rows.append(
                {
                    "treatmentid": treat_id,
                    "patientunitstayid": sid,
                    "treatmentoffset": 30,
                    "treatmentstring": "pulmonary|ventilation and oxygenation|mechanical ventilation",
                    "activeupondischarge": bool(expired[idx]),
                }
            )
            treat_id += 1
        if p == 3 and base_creat > 3.2:
            treat_rows.append(
                {
                    "treatmentid": treat_id,
                    "patientunitstayid": sid,
                    "treatmentoffset": 240,
                    "treatmentstring": "renal|dialysis|CRRT",
                    "activeupondischarge": False,
                }
            )
            treat_id += 1

    tables_map = {
        "patient.csv.gz": patient_df,
        "vitalPeriodic.csv.gz": pd.DataFrame(vital_rows),
        "lab.csv.gz": pd.DataFrame(lab_rows),
        "intakeOutput.csv.gz": pd.DataFrame(io_rows),
        "treatment.csv.gz": pd.DataFrame(treat_rows),
        "nurseCharting.csv.gz": pd.DataFrame(nurse_rows),
    }

    for fname, df in tables_map.items():
        out_path = raw_dir / fname
        df.to_csv(out_path, index=False, compression="gzip")
        size_kb = out_path.stat().st_size / 1024.0
        logger.info("Generated %s: %d rows (%.1f KB)", fname, len(df), size_kb)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download PhysioNet eICU-CRD Demo v2.0.1 tables or synthesize a 3,000-patient ICU cohort."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Target directory for raw .csv.gz tables (default: backend/data/raw/).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=4,
        help="Maximum download retries per table (default: 4).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=30,
        help="HTTP request timeout in seconds (default: 30).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download tables even if they already exist locally.",
    )
    parser.add_argument(
        "--generate-realistic-cohort",
        action="store_true",
        help="Synthesize 3,000 clinically calibrated ICU patient trajectories following SOFA distributions.",
    )
    parser.add_argument(
        "--n-patients",
        type=int,
        default=3000,
        help="Number of synthetic patients to generate when using --generate-realistic-cohort (default: 3000).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.generate_realistic_cohort:
        generate_realistic_cohort(args.raw_dir, n_patients=args.n_patients)
        return 0

    success = download_eicu_demo(
        raw_dir=args.raw_dir,
        max_retries=args.max_retries,
        timeout=args.timeout,
        overwrite=args.overwrite,
    )
    if not success:
        logger.warning(
            "PhysioNet eICU-CRD Demo download failed or was rate-limited. "
            "Falling back to --generate-realistic-cohort (%d patients)...",
            args.n_patients,
        )
        generate_realistic_cohort(args.raw_dir, n_patients=args.n_patients)
    return 0


if __name__ == "__main__":
    sys.exit(main())
