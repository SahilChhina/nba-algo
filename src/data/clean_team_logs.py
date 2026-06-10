"""Phase 2: clean raw team game logs into a standardized per-team-per-game table.

Merges basic box score with advanced metrics (pace, off/def rating, reb%), then
self-joins on game_id to attach what the OPPONENT did -> the *_allowed columns
that drive opponent-defensive features later.

Reads data/raw/team_logs_basic_*.parquet + team_logs_adv_*.parquet,
writes data/processed/team_logs.parquet.
"""
from __future__ import annotations

import glob

import pandas as pd

from src.config import PROCESSED_DIR, RAW_DIR, get_logger
from src.data.utils import parse_matchup, standardize_abbr

logger = get_logger("data.clean_team")

BASIC_MAP = {
    "TEAM_ID": "team_id",
    "TEAM_ABBREVIATION": "team",
    "GAME_ID": "game_id",
    "GAME_DATE": "game_date",
    "PTS": "pts",
    "REB": "reb",
    "AST": "ast",
    "FG3M": "threes_made",
    "FG3A": "threes_att",
    "FGA": "fga",
    "FG_PCT": "fg_pct",
    "FG3_PCT": "three_pct",
    "FTA": "fta",
    "TOV": "tov",
    "OREB": "oreb",
    "DREB": "dreb",
    "season_type": "season_type",
}
ADV_COLS = {
    "TEAM_ID": "team_id",
    "GAME_ID": "game_id",
    "PACE": "pace",
    "OFF_RATING": "off_rating",
    "DEF_RATING": "def_rating",
    "REB_PCT": "reb_pct",
    "DREB_PCT": "dreb_pct",
    "OREB_PCT": "oreb_pct",
}
# Opponent's offensive output = what THIS team allowed.
ALLOWED_FROM = {
    "pts": "pts_allowed",
    "reb": "reb_allowed",
    "ast": "ast_allowed",
    "threes_made": "threes_made_allowed",
    "threes_att": "threes_att_allowed",
    "fga": "fga_allowed",
    "fg_pct": "fg_pct_allowed",
    "three_pct": "three_pct_allowed",
    "fta": "fta_allowed",
    "tov": "tov_forced",  # opponent turnovers = turnovers this team forced
}


def _load(pattern: str) -> pd.DataFrame:
    files = sorted(glob.glob(str(RAW_DIR / pattern)))
    if not files:
        raise FileNotFoundError(f"No raw files matching {pattern}. Run fetch_nba_data first.")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def clean() -> pd.DataFrame:
    basic = _load("team_logs_basic_*.parquet").rename(columns=BASIC_MAP)
    adv = _load("team_logs_adv_*.parquet")[list(ADV_COLS)].rename(columns=ADV_COLS)
    logger.info("loaded %d basic / %d advanced team-game rows", len(basic), len(adv))

    parsed = basic["MATCHUP"].apply(parse_matchup)
    basic["team"] = parsed.apply(lambda t: t[0])
    basic["opponent"] = parsed.apply(lambda t: t[1])
    basic["home_game"] = parsed.apply(lambda t: t[2]).astype(int)
    basic["game_date"] = pd.to_datetime(basic["game_date"]).dt.tz_localize(None)
    basic["season"] = basic["SEASON_ID"].astype(str).str[-4:].astype(int)

    keep = [v for v in BASIC_MAP.values() if v in basic.columns] + [
        "opponent", "home_game", "season",
    ]
    keep = list(dict.fromkeys(keep))  # dedupe; 'team' is already in BASIC_MAP values
    basic = basic[keep]

    df = basic.merge(adv, on=["team_id", "game_id"], how="left")

    # Self-join to attach opponent box (the *_allowed columns).
    opp = df[["game_id", "team"] + list(ALLOWED_FROM)].rename(
        columns={"team": "opponent", **ALLOWED_FROM}
    )
    df = df.merge(opp, on=["game_id", "opponent"], how="left")

    df["team"] = df["team"].map(standardize_abbr)
    df["opponent"] = df["opponent"].map(standardize_abbr)

    before = len(df)
    df = df.drop_duplicates(subset=["team_id", "game_id"])
    df = df.sort_values(["team", "game_date", "game_id"]).reset_index(drop=True)
    logger.info("dropped %d duplicate team-game rows", before - len(df))

    out = PROCESSED_DIR / "team_logs.parquet"
    df.to_parquet(out, index=False)
    logger.info("wrote %d clean team-game rows -> %s", len(df), out)
    return df


if __name__ == "__main__":
    clean()
