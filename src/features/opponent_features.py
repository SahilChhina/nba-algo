"""Opponent defensive context + game-script proxies (PRD sections 9.7, 9.9, 9.10).

Leakage rule: every opponent/team metric is SEASON-TO-DATE (expanding mean within
the season, shifted by one game), so a game's features never include its own box
score or any future game. The opponent's profile is read from THEIR own team-log
row in the same game (joined on game_id), using their pre-game running averages.

Since the free odds tier has no historical lines, the Vegas spread/total are not
available for past games. We instead derive leakage-free game-script proxies from
our own season-to-date data (combined pace, net-rating differential as a blowout
proxy). The real Vegas line is folded in at prediction time and used as a baseline.
"""
from __future__ import annotations

import pandas as pd

from src.config import get_logger

logger = get_logger("features.opponent")

# Defensive (allowed) columns we summarize season-to-date for each team.
ALLOWED_COLS = [
    "def_rating", "pace", "pts_allowed", "reb_allowed", "ast_allowed",
    "threes_made_allowed", "threes_att_allowed", "fg_pct_allowed",
    "three_pct_allowed", "fta_allowed", "tov_forced", "off_rating",
]
LEAGUE_COLS = ["pts_allowed", "reb_allowed", "ast_allowed", "threes_att_allowed", "pace"]


def _team_to_date(team_logs: pd.DataFrame) -> pd.DataFrame:
    """Per (team, game_id): season-to-date (shifted) means of allowed/rating cols,
    plus league season-to-date baselines for the same date."""
    t = team_logs.sort_values(["team", "season", "game_date", "game_id"]).copy()

    for c in ALLOWED_COLS:
        shifted = t.groupby(["team", "season"])[c].shift(1)
        t[f"{c}_td"] = shifted.groupby([t["team"], t["season"]]).transform(
            lambda s: s.expanding(min_periods=1).mean()
        )

    # Net rating to-date (off - def) as a strength proxy for game script.
    t["net_rating_td"] = t["off_rating_td"] - t["def_rating_td"]

    # League season-to-date baselines (running mean across all team-games).
    lg = t.sort_values(["season", "game_date", "game_id"]).copy()
    for c in LEAGUE_COLS:
        shifted = lg.groupby("season")[c].shift(1)
        lg[f"league_{c}_td"] = shifted.groupby(lg["season"]).transform(
            lambda s: s.expanding(min_periods=1).mean()
        )
    league_cols = [f"league_{c}_td" for c in LEAGUE_COLS]
    t = t.merge(lg[["team", "game_id"] + league_cols], on=["team", "game_id"], how="left")
    return t


def add_opponent_features(df: pd.DataFrame, team_logs: pd.DataFrame) -> pd.DataFrame:
    """Attach opponent defensive profile, own-team pace/strength, and game-script proxies."""
    df = df.copy()
    td = _team_to_date(team_logs)

    td_cols = [f"{c}_td" for c in ALLOWED_COLS] + ["net_rating_td"]
    league_cols = [f"league_{c}_td" for c in LEAGUE_COLS]

    # --- opponent defensive profile (join opponent's own row via game_id) ---
    opp = td[["team", "game_id"] + td_cols + league_cols].rename(
        columns={"team": "opponent", **{c: f"opp_{c}" for c in td_cols}}
    )
    df = df.merge(opp, on=["opponent", "game_id"], how="left")

    # --- our own team's pace + strength (join own row via game_id) ---
    own = td[["team", "game_id", "pace_td", "net_rating_td"]].rename(
        columns={"pace_td": "team_pace_td", "net_rating_td": "team_net_rating_td"}
    )
    df = df.merge(own, on=["team", "game_id"], how="left")

    # --- game-script proxies (leakage-free, from season-to-date data) ---
    df["combined_pace"] = (df["team_pace_td"] + df["opp_pace_td"]) / 2
    df["expected_margin_proxy"] = df["team_net_rating_td"] - df["opp_net_rating_td"]

    # --- defensive-style proxies vs league season-to-date ---
    df["opponent_allows_high_3pa"] = (
        df["opp_threes_att_allowed_td"] > df["league_threes_att_allowed_td"]
    ).astype("Int64")
    df["opponent_pass_funnel"] = (
        (df["opp_ast_allowed_td"] > df["league_ast_allowed_td"])
        & (df["opp_pts_allowed_td"] < df["league_pts_allowed_td"])
    ).astype("Int64")
    df["opponent_rebound_weakness"] = df["opp_reb_allowed_td"] - df["league_reb_allowed_td"]
    df["opponent_slow_pace"] = (df["opp_pace_td"] < df["league_pace_td"]).astype("Int64")

    return df
