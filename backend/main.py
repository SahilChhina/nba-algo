"""FastAPI service for the CourtEdge Top Edges board.

Serves the latest edge board produced by `src.serving.slate`. This is a read-only
analytics surface: it exposes model-vs-market discrepancies and never recommends a
wager or stake (PRD section 19).
"""
from __future__ import annotations

import json
import os
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from src.config import PREDICTIONS_DIR, get_logger

logger = get_logger("backend.main")

# CORS_ORIGINS env var: comma-separated list of allowed origins.
# Set this on Railway to include your Vercel frontend URL.
_raw_origins = os.getenv("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
CORS_ORIGINS = [o.strip() for o in _raw_origins.split(",") if o.strip()]

app = FastAPI(
    title="CourtEdge API",
    description="NBA player-prop projections vs. market lines. Analytics only — not betting advice.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["GET"],
    allow_headers=["*"],
)


def _load_latest() -> dict:
    path = PREDICTIONS_DIR / "edges_latest.json"
    if not path.exists():
        raise HTTPException(status_code=404,
                            detail="No edge board found. Run `python -m src.serving.slate` first.")
    return json.loads(path.read_text())


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/edges")
def edges(
    stat: Optional[str] = Query(None, description="Filter by stat: points|rebounds|assists|threes|pra"),
    direction: Optional[str] = Query(None, description="Filter by direction: OVER|UNDER"),
    limit: int = Query(100, ge=1, le=500, description="Max rows to return"),
) -> dict:
    """Return the latest ranked edge board, optionally filtered."""
    payload = _load_latest()
    rows = payload["edges"]

    if stat:
        rows = [r for r in rows if r["stat"] == stat.lower()]
    if direction:
        rows = [r for r in rows if r["direction"] == direction.upper()]
    rows = rows[:limit]

    return {
        "generated_at": payload["generated_at"],
        "date": payload["date"],
        "n_edges": len(rows),
        "total_edges": payload["n_edges"],
        "edges": rows,
    }
