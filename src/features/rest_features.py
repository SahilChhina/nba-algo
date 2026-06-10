"""Schedule context: rest, back-to-backs, season phase, and playoff/series state.

All series counts are "before this game" (shifted) so they never leak the current
result. Rest and series features are computed at team-game level from team_logs,
then joined onto player rows.
"""
from __future__ import annotations

import pandas as pd

from src.config import get_logger

logger = get_logger("features.rest")


def _team_schedule(team_logs: pd.DataFrame) -> pd.DataFrame:
    """Per (team, game_id): rest days, back-to-back, and series state."""
    t = team_logs[
        ["team", "opponent", "game_id", "game_date", "season", "season_type", "pts", "pts_allowed"]
    ].copy()
    t = t.sort_values(["team", "game_date", "game_id"]).reset_index(drop=True)

    # Rest / back-to-back (per team across the whole schedule)
    prev_date = t.groupby("team")["game_date"].shift(1)
    t["rest_days"] = (t["game_date"] - prev_date).dt.days
    t["rest_days"] = t["rest_days"].clip(upper=10)  # cap long gaps (all-star break)
    t["is_back_to_back"] = (t["rest_days"] == 1).astype("Int64")

    # Playoff series state: identify each series by season + unordered team pair.
    t["won"] = (t["pts"] > t["pts_allowed"]).astype(int)
    is_po = t["season_type"] == "Playoffs"
    lo = t[["team", "opponent"]].min(axis=1)
    hi = t[["team", "opponent"]].max(axis=1)
    t["series_id"] = t["season"].astype(str) + "_" + lo + "-" + hi
    t.loc[~is_po, "series_id"] = pd.NA

    po = t[is_po].sort_values(["series_id", "team", "game_date", "game_id"]).copy()
    # Game number within the series, from this team's perspective (1-indexed).
    po["series_game_number"] = po.groupby(["series_id", "team"]).cumcount() + 1
    # Wins by each side BEFORE the current game (shifted cumulative).
    po["team_series_wins_before"] = (
        po.groupby(["series_id", "team"])["won"].apply(lambda s: s.shift(1).cumsum()).reset_index(level=[0, 1], drop=True)
    ).fillna(0)
    # Opponent wins before = (games played before) - (team wins before).
    po["games_before"] = po["series_game_number"] - 1
    po["opp_series_wins_before"] = po["games_before"] - po["team_series_wins_before"]
    po["facing_elimination"] = (po["opp_series_wins_before"] >= 3).astype(int)
    po["closeout_chance"] = (po["team_series_wins_before"] >= 3).astype(int)

    series_cols = [
        "series_game_number", "team_series_wins_before", "opp_series_wins_before",
        "facing_elimination", "closeout_chance",
    ]
    t = t.merge(po[["team", "game_id"] + series_cols], on=["team", "game_id"], how="left")
    for c in series_cols:
        t[c] = t[c].fillna(0)
    return t


def add_rest_and_context(df: pd.DataFrame, team_logs: pd.DataFrame) -> pd.DataFrame:
    """Add rest/B2B (team + opponent), season phase, playoff and series features."""
    df = df.copy()
    sched = _team_schedule(team_logs)

    team_side = sched[
        ["team", "game_id", "rest_days", "is_back_to_back", "series_game_number",
         "team_series_wins_before", "opp_series_wins_before", "facing_elimination",
         "closeout_chance"]
    ]
    df = df.merge(team_side, on=["team", "game_id"], how="left")

    opp_side = sched[["team", "game_id", "rest_days", "is_back_to_back"]].rename(
        columns={"team": "opponent", "rest_days": "opp_rest_days", "is_back_to_back": "opp_is_back_to_back"}
    )
    df = df.merge(opp_side, on=["opponent", "game_id"], how="left")

    # Season phase / calendar
    df["is_playoffs"] = (df["season_type"] == "Playoffs").astype(int)
    df["month"] = df["game_date"].dt.month
    # Ordinal phase: 0 early (Oct-Dec), 1 mid (Jan-Feb), 2 late (Mar-Apr+)
    df["season_phase"] = df["month"].map(
        {10: 0, 11: 0, 12: 0, 1: 1, 2: 1, 3: 2, 4: 2, 5: 2, 6: 2}
    ).fillna(1).astype(int)

    df["rest_advantage"] = df["rest_days"].fillna(2) - df["opp_rest_days"].fillna(2)
    return df
