"""Baseline projection models (PRD sections 9.2, 10.1).

These are the bar XGBoost must clear. Every baseline is leakage-safe because it
reads only the pre-computed rolling/matchup columns from the feature table, which
were all built with shift(1) (a game never sees its own box score).

Baselines per stat:
    season   -> player's season-to-date average
    l5/l10/l20 -> rolling means over last 5/10/20 prior games
    weighted -> 0.40*L5 + 0.30*L20 + 0.20*season + 0.10*matchup (PRD 9.2)
    arima    -> per-player one-step time-series forecast (benchmark only, PRD 10.1)

`weighted_average_prediction` is also meant to be fed to XGBoost as a feature.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from src.config import get_logger

logger = get_logger("models.baseline")

# Map the public stat name to the feature-column prefix used in the table.
# (threes is stored as threes_made on the box-score side.)
STAT_PREFIX = {
    "points": "points",
    "rebounds": "rebounds",
    "assists": "assists",
    "threes": "threes_made",
    "pra": "pra",
}

WEIGHTED = {"l5": 0.40, "l20": 0.30, "season": 0.20, "matchup": 0.10}


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    return df[name] if name in df.columns else pd.Series(np.nan, index=df.index)


def baseline_predictions(df: pd.DataFrame, stat: str) -> pd.DataFrame:
    """Return a frame of simple baseline predictions for one stat.

    Columns: season, l5, l10, l20, weighted. Index aligned to df.
    """
    p = STAT_PREFIX[stat]
    season = _col(df, f"{p}_season")
    l5 = _col(df, f"{p}_l5")
    l10 = _col(df, f"{p}_l10")
    l20 = _col(df, f"{p}_l20")
    matchup = _col(df, f"matchup_{p}_avg")

    # Weighted average: fall back to season when L5/L20 missing, and drop the
    # matchup term (re-normalizing weights) when there's no prior matchup.
    l5f = l5.fillna(season)
    l20f = l20.fillna(season)
    has_m = matchup.notna()
    w = WEIGHTED
    weighted = w["l5"] * l5f + w["l20"] * l20f + w["season"] * season
    weighted = weighted + np.where(has_m, w["matchup"] * matchup.fillna(0.0), 0.0)
    # renormalize the non-matchup part up to 1.0 where matchup is absent
    norm_wo_matchup = w["l5"] + w["l20"] + w["season"]
    weighted = np.where(has_m, weighted, weighted / norm_wo_matchup)

    return pd.DataFrame(
        {"season": season, "l5": l5, "l10": l10, "l20": l20,
         "weighted": pd.Series(weighted, index=df.index)},
        index=df.index,
    )


def arima_predictions(
    df: pd.DataFrame, stat: str, order: tuple[int, int, int] = (1, 0, 1),
    min_history: int = 10,
) -> pd.Series:
    """Per-player one-step ARIMA forecast for each game (benchmark only).

    For each player we walk their game series in date order and, at each game,
    fit ARIMA on the PRIOR observations only and forecast the next value. Players
    with fewer than `min_history` prior games (or fits that fail to converge)
    fall back to the expanding mean, so the series stays leakage-safe and total.
    """
    from statsmodels.tsa.arima.model import ARIMA

    actual_col = f"target_{stat}"
    out = pd.Series(np.nan, index=df.index, dtype="float64")

    ordered = df.sort_values(["player_id", "game_date", "game_id"])
    for _pid, g in ordered.groupby("player_id", sort=False):
        y = pd.to_numeric(g[actual_col], errors="coerce").to_numpy()
        idx = g.index
        running_sum, running_n = 0.0, 0
        for i in range(len(y)):
            prior = y[:i]
            if running_n >= 1:
                fallback = running_sum / running_n
            else:
                fallback = np.nan
            pred = fallback
            if i >= min_history and not np.isnan(prior[-min_history:]).any():
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        fit = ARIMA(prior, order=order).fit()
                        pred = float(fit.forecast(steps=1)[0])
                except Exception:
                    pred = fallback
            out.at[idx[i]] = pred
            if not np.isnan(y[i]):
                running_sum += y[i]
                running_n += 1
    return out
