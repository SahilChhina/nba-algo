"""Usage-proxy feature (PRD section 9.5).

True usage rate isn't in the box-score logs, so we approximate involvement with:

    usage_proxy = FGA + 0.44 * FTA + TOV + AST

This is added as a per-game column; its rolling/season versions are produced by
the rolling engine (it is included in the stat list passed to add_rolling_features).
"""
from __future__ import annotations

import pandas as pd


def add_usage_proxy(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["usage_proxy"] = (
        df["fga"].fillna(0)
        + 0.44 * df["fta"].fillna(0)
        + df["turnovers"].fillna(0)
        + df["assists"].fillna(0)
    )
    return df
