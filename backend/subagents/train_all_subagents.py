"""
Train all 5 organ subagents (Pulmonary, Renal, Hepatic, Cardio, Neuro) sequentially,
save all 10 checkpoint files (.joblib and .pt) into backend/weights/,
and run pytest across all 5 subagents.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Dict, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.subagents.base_agent import train_organ_subagent  # noqa: E402
from backend.subagents.cardio_agent import CardioSubagent  # noqa: E402
from backend.subagents.hepatic_agent import HepaticSubagent  # noqa: E402
from backend.subagents.neuro_agent import NeuroSubagent  # noqa: E402
from backend.subagents.pulmonary_agent import PulmonarySubagent  # noqa: E402
from backend.subagents.renal_agent import RenalSubagent  # noqa: E402

DATA_PATH = PROJECT_ROOT / "backend" / "data" / "processed_icu.npz"
WEIGHTS_DIR = PROJECT_ROOT / "backend" / "weights"


def train_all(run_tests: bool = True) -> Dict[str, Tuple[float, float]]:
    """Train all 5 organ subagents sequentially and optionally run pytest."""
    agents = [
        PulmonarySubagent(),
        RenalSubagent(),
        HepaticSubagent(),
        CardioSubagent(),
        NeuroSubagent(),
    ]

    metrics: Dict[str, Tuple[float, float]] = {}
    print(f"Training {len(agents)} organ subagents using {DATA_PATH}...")
    for agent in agents:
        _, auroc, mse = train_organ_subagent(
            agent=agent,
            data_path=DATA_PATH,
            weights_dir=WEIGHTS_DIR,
        )
        metrics[agent.organ_name] = (auroc, mse)

    # Verify all 10 checkpoint files exist
    expected_files = [
        f"{organ}_{ext}"
        for organ in ("pulmonary", "renal", "hepatic", "cardio", "neuro")
        for ext in ("rf.joblib", "nn.pt")
    ]
    missing = [f for f in expected_files if not (WEIGHTS_DIR / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing expected checkpoints: {missing}")

    print(f"\nAll 10 checkpoints verified in {WEIGHTS_DIR}.")

    if run_tests:
        print("\nRunning pytest across all 5 subagents...")
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "backend/tests", "-v"],
            cwd=str(PROJECT_ROOT),
            check=False,
        )
        if proc.returncode != 0:
            raise SystemExit(proc.returncode)

    return metrics


if __name__ == "__main__":
    train_all(run_tests=True)
