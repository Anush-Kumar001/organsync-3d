"""End-to-end verification of the unified FastAPI + React SPA server."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "backend.api.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
        ],
        cwd=str(PROJECT_ROOT),
    )
    try:
        ready = False
        for _ in range(40):
            try:
                r = requests.get("http://127.0.0.1:8000/api/presets", timeout=2)
                if r.status_code == 200:
                    ready = True
                    break
            except Exception:
                time.sleep(0.5)

        if not ready:
            raise RuntimeError("Unified FastAPI server failed to start within 20s")

        r_root = requests.get("http://127.0.0.1:8000/", timeout=5)
        assert r_root.status_code == 200
        assert '<div id="root"></div>' in r_root.text
        print("GET / -> 200 OK (React SPA served)")

        r_presets = requests.get("http://127.0.0.1:8000/api/presets", timeout=5)
        assert r_presets.status_code == 200
        presets = r_presets.json()["presets"]
        assert len(presets) == 4
        print(f"GET /api/presets -> 200 OK ({len(presets)} presets)")

        for pid, pdata in presets.items():
            res = requests.post(
                "http://127.0.0.1:8000/api/analyze",
                json=pdata["vitals"],
                timeout=5,
            )
            assert res.status_code == 200, f"Failed on {pid}: {res.text}"
            body = res.json()
            top = body["top_synergy_protocol"]
            saved = top["organs_saved"] if top else []
            vetoes = [v["action"] for v in body["vetoed_interventions"]]
            surv = body["survival_metrics"]
            print(
                f"POST /api/analyze [{pid}] -> 200 OK | "
                f"{body['inference_ms']} ms | saved={saved} | vetoes={vetoes} | "
                f"surv={surv['baseline_prob']:.4f}->{surv['post_synergy_prob']:.4f}"
            )
    finally:
        proc.terminate()
        proc.wait(timeout=5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
