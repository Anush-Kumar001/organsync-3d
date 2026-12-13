"""Vercel entrypoint for the Multi-Organ ICU CDSS FastAPI backend."""

from backend.api.main import app

__all__ = ["app"]
