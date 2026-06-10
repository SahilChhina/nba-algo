"""Central configuration: paths and settings loaded from the environment.

Secrets (the odds API key) come from a gitignored .env file. Everything else
is a path rooted at the project directory so scripts can run from anywhere.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

# --- Data directories ---
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
FEATURES_DIR = DATA_DIR / "features"
PREDICTIONS_DIR = DATA_DIR / "predictions"
ODDS_DIR = DATA_DIR / "odds"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

for _d in (RAW_DIR, PROCESSED_DIR, FEATURES_DIR, PREDICTIONS_DIR, ODDS_DIR, MODELS_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- Odds API settings ---
ODDS_API_KEY = os.getenv("ODDS_API_KEY", "").strip()
ODDS_REGIONS = os.getenv("ODDS_REGIONS", "us").strip()
ODDS_BOOKMAKER = os.getenv("ODDS_BOOKMAKER", "fanduel").strip()

# --- Stat targets the project models (PRD section 1) ---
STAT_TARGETS = ["points", "rebounds", "assists", "threes", "pra"]

# The Odds API market keys mapped to our internal stat names.
ODDS_MARKET_BY_STAT = {
    "points": "player_points",
    "rebounds": "player_rebounds",
    "assists": "player_assists",
    "threes": "player_threes",
    "pra": "player_points_rebounds_assists",
}


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger
