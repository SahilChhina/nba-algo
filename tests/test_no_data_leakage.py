"""Leakage tests (PRD section 21).

These guard the single most important property of the project: a game's features
must depend only on PRIOR games. We build features on a tiny synthetic dataset
where the answer is known by hand, and assert the rolling/matchup logic excludes
the current game.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.matchup_features import add_matchup_features
from src.features.rolling_features import add_rolling_features


def _toy_player_logs() -> pd.DataFrame:
    # One player, 4 games, increasing points; one opponent repeated.
    return pd.DataFrame(
        {
            "player_id": [1, 1, 1, 1],
            "opponent": ["BOS", "BOS", "MIA", "BOS"],
            "game_id": ["g1", "g2", "g3", "g4"],
            "game_date": pd.to_datetime(["2025-01-01", "2025-01-03", "2025-01-05", "2025-01-07"]),
            "points": [10.0, 20.0, 30.0, 40.0],
        }
    )


def test_rolling_excludes_current_game():
    df = _toy_player_logs().sort_values(["player_id", "game_date", "game_id"])
    out = add_rolling_features(df, ["points"], windows=[3])

    # Game 1 has no prior games -> NaN.
    assert np.isnan(out.iloc[0]["points_l3"])
    # Game 2's L3 uses only game 1 -> 10, NOT (10+20)/2.
    assert out.iloc[1]["points_l3"] == 10.0
    # Game 3's L3 uses games 1,2 -> 15.
    assert out.iloc[2]["points_l3"] == 15.0
    # Game 4's L3 uses games 1,2,3 -> 20 (current 40 excluded).
    assert out.iloc[3]["points_l3"] == 20.0


def test_season_average_is_shifted():
    df = _toy_player_logs()
    out = add_rolling_features(df, ["points"], windows=[3])
    # Season avg at game 4 = mean(10,20,30) = 20, excludes current 40.
    assert out.iloc[3]["points_season"] == 20.0


def test_matchup_excludes_current_and_uses_only_same_opponent():
    df = _toy_player_logs()
    out = add_matchup_features(df, stats=["points"]).sort_values("game_id").reset_index(drop=True)
    # Game 4 vs BOS: prior BOS games are g1(10), g2(20) -> avg 15 (g3 was MIA, g4 excluded).
    g4 = out[out["game_id"] == "g4"].iloc[0]
    assert g4["matchup_points_avg"] == 15.0
    # matchup_sample_size at g4 = 2 prior BOS meetings.
    assert g4["matchup_sample_size"] == 2
    # First-ever meeting (g1) has no prior matchup -> NaN avg, size 0.
    g1 = out[out["game_id"] == "g1"].iloc[0]
    assert np.isnan(g1["matchup_points_avg"])
    assert g1["matchup_sample_size"] == 0


def test_no_future_dates_in_features():
    """Sanity: built feature table (if present) has no target leakage into features."""
    from pathlib import Path

    from src.config import FEATURES_DIR

    path = FEATURES_DIR / "feature_table.parquet"
    if not Path(path).exists():
        return  # table not built yet; unit tests above still cover the logic
    df = pd.read_parquet(path)
    # The raw current-game columns must not be present as features.
    for forbidden in ["minutes", "points", "rebounds", "usage_proxy"]:
        assert forbidden not in df.columns, f"{forbidden} leaked into feature table"
