#!/usr/bin/env bash
set -e

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

echo "Starting OrganSync 3D FastAPI backend on http://127.0.0.1:8000 ..."
uvicorn backend.api.main:app --reload --host 127.0.0.1 --port 8000 &
BACKEND_PID=$!

trap 'kill $BACKEND_PID 2>/dev/null || true' EXIT

echo "Starting OrganSync 3D Vite frontend on http://127.0.0.1:5173 ..."
cd "$ROOT_DIR/frontend"
npm run dev
