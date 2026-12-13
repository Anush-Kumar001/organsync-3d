@echo off
setlocal
cd /d "%~dp0"

echo Starting OrganSync 3D FastAPI backend on http://127.0.0.1:8000 ...
start "OrganSync-Backend" cmd /k "uvicorn backend.api.main:app --reload --host 127.0.0.1 --port 8000"

echo Starting OrganSync 3D Vite frontend on http://127.0.0.1:5173 ...
cd frontend
npm run dev
