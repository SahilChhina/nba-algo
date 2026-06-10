"""Player-vs-opponent matchup history (PRD section 9.8).

For each player-game we summarize how the player has done against THIS opponent
in PRIOR games only (shift(1)). matchup_sample_size tells the model how reliable
the matchup average is (the PRD note: discount matchup signal below ~3 games).
"""
from __future__ import annotations

import pandas as pd

MATCHUP_STATS = ["points", "rebounds", "assists", "threes_made", "pra"]


def add_matchup_features(df: pd.DataFrame, stats: list[str] = MATCHUP_STATS) -> pd.DataFrame:
    """Add matchup_{stat}_avg (career-to-date vs opp), matchup_{stat}_l3, and
    matchup_sample_size. Assumes df sorted by [player_id, game_date, game_id]."""
    df = df.copy()
    df = df.sort_values(["player_id", "opponent", "game_date", "game_id"])

    grp = df.groupby(["player_id", "opponent"])
    for stat in stats:
        shifted = grp[stat].shift(1)
        sgrp = shifted.groupby([df["player_id"], df["opponent"]])
        df[f"matchup_{stat}_avg"] = sgrp.transform(lambda s: s.expanding(min_periods=1).mean())
        df[f"matchup_{stat}_l3"] = sgrp.transform(lambda s: s.rolling(3, min_periods=1).mean())

    # Sample size = number of prior games vs this opponent.
    df["matchup_sample_size"] = grp.cumcount()  # 0 for first meeting, etc.

    df = df.sort_values(["player_id", "game_date", "game_id"]).reset_index(drop=True)
    return df


def add_matchup_diffs(df: pd.DataFrame, stats: list[str] = MATCHUP_STATS) -> pd.DataFrame:
    """matchup_{stat}_diff = matchup average vs opp minus season average.

    Run AFTER rolling features so `{stat}_season` exists.
    """
    df = df.copy()
    for stat in stats:
        avg, season = f"matchup_{stat}_avg", f"{stat}_season"
        if avg in df.columns and season in df.columns:
            df[f"matchup_{stat}_diff"] = df[avg] - df[season]
    return df
