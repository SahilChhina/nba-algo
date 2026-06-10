"""Leakage-safe rolling features.

The core rule (PRD section 12): every rolling/expanding statistic is computed on
`shift(1)` within each player, so the current game is NEVER part of its own
feature. All windows use min_periods=1 so early-season games still get values
(from however many prior games exist) rather than NaN.
"""
from __future__ import annotations

import pandas as pd

from src.config import get_logger

logger = get_logger("features.rolling")

# Stats we roll. Targets' own history + the support stats that drive them.
TARGET_STATS = ["points", "rebounds", "assists", "threes_made", "pra"]
SUPPORT_STATS = ["minutes", "fga", "fta", "threes_att"]
WINDOWS = [3, 5, 10, 20]

# (stat, window) pairs that also get a recent-form delta vs season average.
FORM_DELTA_STATS = ["points", "minutes", "fga", "threes_att", "usage_proxy"]


def _grouped_shifted(df: pd.DataFrame, stat: str, group: str = "player_id") -> pd.core.groupby.SeriesGroupBy:
    return df.groupby(group)[stat]


def add_rolling_features(
    df: pd.DataFrame,
    stats: list[str],
    windows: list[int] = WINDOWS,
    group: str = "player_id",
) -> pd.DataFrame:
    """Add `{stat}_l{w}` rolling means, `{stat}_season` expanding mean, and
    `{stat}_std10` rolling volatility for each stat. Assumes df is already
    sorted by [group, game_date, game_id].
    """
    df = df.copy()
    for stat in stats:
        if stat not in df.columns:
            logger.warning("stat %s missing, skipping", stat)
            continue
        grp = df.groupby(group)[stat]
        shifted = grp.shift(1)  # exclude current game
        shifted_grp = shifted.groupby(df[group])
        for w in windows:
            df[f"{stat}_l{w}"] = shifted_grp.transform(
                lambda s, _w=w: s.rolling(_w, min_periods=1).mean()
            )
        df[f"{stat}_season"] = shifted_grp.transform(
            lambda s: s.expanding(min_periods=1).mean()
        )
        df[f"{stat}_std10"] = shifted_grp.transform(
            lambda s: s.rolling(10, min_periods=2).std()
        )
    return df


def add_form_deltas(df: pd.DataFrame, stats: list[str] = FORM_DELTA_STATS) -> pd.DataFrame:
    """Recent-form signals: L5 average minus season average (role-change detector)."""
    df = df.copy()
    for stat in stats:
        l5, season = f"{stat}_l5", f"{stat}_season"
        if l5 in df.columns and season in df.columns:
            df[f"{stat}_l5_minus_season"] = df[l5] - df[season]
    # Minutes-specific extras
    if "minutes" in df.columns:
        df["prev_game_minutes"] = df.groupby("player_id")["minutes"].shift(1)
        # cumulative recent minutes load (fatigue), previous 5 games
        shifted_min = df.groupby("player_id")["minutes"].shift(1)
        df["minutes_load_l5"] = shifted_min.groupby(df["player_id"]).transform(
            lambda s: s.rolling(5, min_periods=1).sum()
        )
    return df
