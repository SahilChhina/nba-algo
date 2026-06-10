"""Model dataset assembly + time-based split (PRD sections 11, 12, 13.3).

Loads the leakage-safe feature table, re-attaches `minutes` from the processed
player logs (needed as the stage-1 target and the Poisson exposure — it's a
post-game label, not a feature, so it is never put in X), and produces a
chronological train/validation split. No random splitting: the validation set is
the most recent slice of the season so evaluation mirrors real deployment.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import FEATURES_DIR, PROCESSED_DIR, get_logger

logger = get_logger("models.dataset")

# Pre-game flags that live in ID_COLS but are legitimate, leakage-free features.
EXTRA_FEATURES = ["home_game"]
# Component stats whose counts the two-stage model predicts directly.
COMPONENT_STATS = ["points", "rebounds", "assists", "threes"]
ALL_STATS = ["points", "rebounds", "assists", "threes", "pra"]
# target_threes maps to the box-score column threes_made.
TARGET_COL = {s: f"target_{s}" for s in ALL_STATS}


@dataclass
class Dataset:
    train: pd.DataFrame
    valid: pd.DataFrame
    feature_cols: list[str]
    cutoff: pd.Timestamp

    def X(self, split: str) -> pd.DataFrame:
        df = getattr(self, split)
        return df[self.feature_cols].astype("float32")


def _feature_columns() -> list[str]:
    meta = json.loads((FEATURES_DIR / "feature_columns.json").read_text())
    cols = list(meta["feature_cols"])
    for c in EXTRA_FEATURES:
        if c not in cols:
            cols.append(c)
    return cols


def prepare_frame(min_minutes: float = 1.0) -> tuple[pd.DataFrame, list[str]]:
    """Load the feature table, attach minutes, drop DNPs, coerce features to float.

    Returns the full chronologically-sorted frame and the feature-column list.
    Used by both the holdout loader and the rolling backtest so they share one
    leakage-safe preparation path.
    """
    df = pd.read_parquet(FEATURES_DIR / "feature_table.parquet")

    logs = pd.read_parquet(PROCESSED_DIR / "player_logs.parquet")[
        ["player_id", "game_id", "minutes"]
    ]
    df = df.merge(logs, on=["player_id", "game_id"], how="left")
    df["minutes"] = pd.to_numeric(df["minutes"], errors="coerce")

    before = len(df)
    df = df[df["minutes"] >= min_minutes].copy()
    logger.info("dropped %d DNP/low-minute rows (minutes < %.1f)", before - len(df), min_minutes)

    df = df.sort_values(["game_date", "player_id", "game_id"]).reset_index(drop=True)

    feature_cols = _feature_columns()
    # Coerce nullable-int / object feature cols to float so XGBoost sees clean NaN.
    for c in feature_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    return df, feature_cols


def load_dataset(holdout_frac: float = 0.2, min_minutes: float = 1.0) -> Dataset:
    """Assemble the modeling frame, drop DNPs, and split by date.

    `min_minutes` filters out did-not-play rows (minutes==0) so the minutes and
    per-minute-rate models train only on games the player actually played.
    """
    df, feature_cols = prepare_frame(min_minutes=min_minutes)
    cutoff = df["game_date"].quantile(1.0 - holdout_frac)
    train = df[df["game_date"] < cutoff].reset_index(drop=True)
    valid = df[df["game_date"] >= cutoff].reset_index(drop=True)
    logger.info("split: train=%d valid=%d  cutoff=%s  features=%d",
                len(train), len(valid), cutoff.date(), len(feature_cols))

    return Dataset(train=train, valid=valid, feature_cols=feature_cols, cutoff=cutoff)
