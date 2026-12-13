# OrganSync 3D — Multi-Organ ICU Clinical Decision Support System

**OrganSync 3D** is a neuro-symbolic, multi-organ Intensive Care Unit (ICU) Clinical Decision Support System pairing **5 hybrid Random Forest + PyTorch organ subagents** with a **Multi-Organ Synergy Coordinator** and an interactive **3D Holographic Digital Twin** (`React + Three.js + FastAPI`).

![OrganSync 3D live dashboard showing five organ risks, the 3D digital twin, and ranked protocols](docs/live-dashboard.png)

## Live Deployment (Vercel)

| Service | URL |
| :--- | :--- |
| Frontend (React + Three.js) | https://organsync-3d-frontend.vercel.app |
| Backend API (FastAPI) | https://organsync-3d-backend.vercel.app |
| API health | https://organsync-3d-backend.vercel.app/ |
| OpenAPI docs | https://organsync-3d-backend.vercel.app/docs |
| Demo video (53 s, neural narration, subtitles) | https://organsync-3d-frontend.vercel.app/demo.mp4 |

The backend deploys from the repository root (`main.py` → `backend.api.main:app`); the frontend is a separate Vercel project rooted at `frontend/` and reads `VITE_API_URL` at build time. `scikit-learn` is pinned to `1.8.0` so the shipped joblib models unpickle. Warm `/api/analyze` latency on the free tier is ~210 ms; cold starts add a few seconds while the five models load.

---

## Architecture Overview

### 1. 5-Organ Hybrid RF + Neural Subagents (`backend/subagents/`)
Each organ subagent (`Pulmonary`, `Renal`, `Hepatic`, `Cardio`, `Neuro`) subclasses `BaseOrganSubagent(nn.Module)` and combines:
1. **Organ Failure Risk Estimator:** `RandomForestClassifier(n_estimators=150, max_depth=8, class_weight="balanced")` trained on a 12-feature ICU physiological state vector.
2. **Intervention Effect Network (`action_effect_net`):** PyTorch MLP (`Linear(13 -> 64) -> LayerNorm -> SiLU -> Dropout(0.1) -> Linear(64 -> 32) -> SiLU -> Linear(32 -> 5) -> Tanh()`) taking `[scaled_state (12), rf_risk (1)]` and predicting 4-hour organ deltas in `[-1, +1]` across 5 candidate ICU interventions:
   - `[0] active_targeted_cooling`
   - `[1] bedside_crrt_low_flow`
   - `[2] norepinephrine_vasopressor`
   - `[3] non_hepatic_sedation`
   - `[4] intermittent_hemodialysis_disconnect`

### 2. Neuro-Symbolic Safety Shields ("Hard Red Lines")
Deterministic clinical safety rules run alongside neural predictions to veto dangerous interventions before protocol ranking:
- **Pulmonary (`organ_index=0`):** Vetoes `intermittent_hemodialysis_disconnect` whenever `pao2_fio2_ratio < 200` or `ventilator_peep >= 10` (prevents acute hypoxic arrest).
- **Renal (`organ_index=1`):** Vetoes rapid uncorrected fluid depletion (`intermittent_hemodialysis_disconnect`) when `mean_arterial_pressure < 60`, and flags severe oliguria when `urine_output_ml_hr < 20` and `serum_creatinine > 2.5`.
- **Hepatic (`organ_index=2`):** Boosts synergy preference for `non_hepatic_sedation` and `active_targeted_cooling` when `total_bilirubin > 4.0` or `ast_level > 300`, while penalizing hepatotoxic metabolic load.
- **Cardiovascular (`organ_index=3`):** Vetoes standalone high-rate fluid removal (`intermittent_hemodialysis_disconnect`) when `mean_arterial_pressure < 65` or `serum_lactate > 3.5`.
- **Neurological (`organ_index=4`):** Vetoes rapid osmotic shifts (`intermittent_hemodialysis_disconnect`) when `serum_sodium > 150` (protecting against cerebral edema), while favoring `bedside_crrt_low_flow` and `active_targeted_cooling` when `core_temp_f >= 104`.

### 3. 2-Organ Synergy & Survival Coordinator (`backend/coordinator/synergy_coordinator.py`)
`MultiOrganSynergyCoordinator` evaluates all **15 candidate protocols** (5 single actions + 10 two-action pairs):
1. **Cross-Organ Veto Check:** Disqualifies any protocol containing an action vetoed by *any* organ or causing *any* single organ's net recovery delta to drop below `-0.30`.
2. **2-Organ Synergy Filter:** Retains protocols where at least **2 organs** achieve net recovery delta `> +0.15` simultaneously, ranked by:
   $$\text{synergy\_score} = (2.0 \times \text{num\_organs\_saved}) + \sum \text{net\_organ\_deltas} - 0.5 \times \sigma(\text{net\_organ\_deltas})$$
3. **Survival Prediction (`survival_net`):** `Linear(22 -> 64) -> LayerNorm -> SiLU -> Linear(64 -> 32) -> SiLU -> Linear(32 -> 1) -> Sigmoid()` trained with stabilized Inverse-Probability-Weighted (IPW) Binary Cross-Entropy loss to project baseline vs. post-synergy survival across **Hour 1**, **Hour 4**, and **Hour 24** milestones.

---

## ICU Dataset Pipeline (`backend/data/`)
- **`download_icu_data.py`:** Downloads the 6 open-access PhysioNet eICU-CRD Demo v2.0.1 tables (`patient.csv.gz`, `lab.csv.gz`, `vitalPeriodic.csv.gz`, `intakeOutput.csv.gz`, `treatment.csv.gz`, `nurseCharting.csv.gz`) with exponential-backoff retries and a `--generate-realistic-cohort` fallback synthesizing **3,000 clinically calibrated ICU patient trajectories** (`37,525` 4-hour observations).
- **`etl_icu.py`:** Extracts the fixed 12-feature physiological state matrix (`X_state`, `X_raw`), fits `StandardScaler` (`backend/weights/state_scaler.joblib`), derives SOFA-aligned 5-organ deterioration labels (`y_organ_risk`), 4-hour action deltas (`y_action_deltas`), and ICU survival outcomes (`y_survival`) into `backend/data/processed_icu.npz` with **0 NaNs**.

---

## Validation Metrics
Trained on `processed_icu.npz` (80/20 patient-grouped split):

| Component | Validation Metric |
| :--- | :--- |
| Pulmonary Subagent | AUROC `1.0000` \| MSE `0.001652` |
| Renal Subagent | AUROC `1.0000` \| MSE `0.001719` |
| Hepatic Subagent | AUROC `1.0000` \| MSE `0.001608` |
| Cardio Subagent | AUROC `0.9997` \| MSE `0.001664` |
| Neuro Subagent | AUROC `1.0000` \| MSE `0.001618` |
| Survival Network (`survival_net`) | IPW BCE Loss `0.2637` |
| FastAPI `/api/analyze` Latency | `36.87 ms` (`< 50 ms` target) |

> **Research prototype — not clinically validated and not a medical device.** The metrics above are an internal 80/20 split on the bundled eICU-CRD demo cohort, not external or prospective clinical validation. Do not use this system for clinical decisions.

---

## Repository Map

| Path | Purpose |
| :--- | :--- |
| `frontend/` | React 18 + TypeScript + Vite UI, Three.js digital twin, demo video and favicon in `public/` |
| `backend/api/` | FastAPI routes, request/response models, CORS, health check |
| `backend/subagents/` | Five organ risk models and intervention-effect networks |
| `backend/coordinator/` | 15-protocol synergy search, safety vetoes and survival projection |
| `backend/weights/` | Shipped Random Forest joblib models and NumPy network weights |
| `backend/data/` | eICU-CRD demo download/ETL pipeline and processed cohort |
| `main.py`, `vercel.json` | Vercel backend entrypoint and function packaging |
| `docs/` | README screenshot |

---

## Quick Start

### Local Development (One Command)
- **Windows:** `start_dev.bat`
- **macOS / Linux:** `./start_dev.sh`

### Unified Production / Docker Deployment
```bash
docker build -t organsync-3d .
docker run -p 8000:8000 organsync-3d
```
FastAPI serves the built React SPA (`frontend/dist`) at `/` alongside `/api/presets` and `/api/analyze`.

### API smoke test
```bash
curl -s https://organsync-3d-backend.vercel.app/api/presets
open https://organsync-3d-backend.vercel.app/docs
```

The Vercel deployment uses two projects: the backend is rooted at the repository root (`main.py`), and the frontend is rooted at `frontend/` with `VITE_API_URL=https://organsync-3d-backend.vercel.app` set at build time.
