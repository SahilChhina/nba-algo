"""Phase 2: clean raw player game logs into a standardized schema.

Reads data/raw/player_logs_*.parquet, outputs data/processed/player_logs.parquet
with snake_case columns, parsed matchup (team/opponent/home_game), normalized
names, deduped and sorted chronologically per player.
"""
from __future__ import annotations

import glob

import pandas as pd

from src.config import PROCESSED_DIR, RAW_DIR, get_logger
from src.data.utils import normalize_player_name, parse_matchup, standardize_abbr

logger = get_logger("data.clean_player")

# raw nba_api column -> internal name
COLUMN_MAP = {
    "PLAYER_ID": "player_id",
    "PLAYER_NAME": "player_name",
    "TEAM_ID": "team_id",
    "TEAM_ABBREVIATION": "team",
    "GAME_ID": "game_id",
    "GAME_DATE": "game_date",
    "MIN": "minutes",
    "PTS": "points",
    "REB": "rebounds",
    "AST": "assists",
    "FG3M": "threes_made",
    "FG3A": "threes_att",
    "FGM": "fgm",
    "FGA": "fga",
    "FTM": "ftm",
    "FTA": "fta",
    "OREB": "oreb",
    "DREB": "dreb",
    "STL": "steals",
    "BLK": "blocks",
    "TOV": "turnovers",
    "PF": "fouls",
    "PLUS_MINUS": "plus_minus",
    "WL": "win_loss",
    "season_type": "season_type",
}


def clean() -> pd.DataFrame:
    files = sorted(glob.glob(str(RAW_DIR / "player_logs_*.parquet")))
    if not files:
        raise FileNotFoundError("No raw player_logs_*.parquet found. Run fetch_nba_data first.")

    frames = [pd.read_parquet(f) for f in files]
    df = pd.concat(frames, ignore_index=True)
    logger.info("loaded %d raw player-game rows from %d file(s)", len(df), len(files))

    df = df.rename(columns=COLUMN_MAP)

    # Parse matchup -> team/opponent/home_game (team from matchup may differ in
    # casing; trust the parsed values for opponent + home flag).
    parsed = df["MATCHUP"].apply(parse_matchup)
    df["team"] = parsed.apply(lambda t: t[0])
    df["opponent"] = parsed.apply(lambda t: t[1])
    df["home_game"] = parsed.apply(lambda t: t[2]).astype(int)

    df["game_date"] = pd.to_datetime(df["game_date"]).dt.tz_localize(None)
    df["team"] = df["team"].map(standardize_abbr)
    df["opponent"] = df["opponent"].map(standardize_abbr)
    df["player_name_norm"] = df["player_name"].map(normalize_player_name)
    df["season"] = df["SEASON_ID"].astype(str).str[-4:].astype(int)

    keep = [v for v in COLUMN_MAP.values() if v in df.columns] + [
        "opponent", "home_game", "player_name_norm", "season",
    ]
    df = df[keep].copy()

    numeric = [
        "minutes", "points", "rebounds", "assists", "threes_made", "threes_att",
        "fgm", "fga", "ftm", "fta", "oreb", "dreb", "steals", "blocks",
        "turnovers", "fouls", "plus_minus",
    ]
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["pra"] = df["points"] + df["rebounds"] + df["assists"]

    before = len(df)
    df = df.drop_duplicates(subset=["player_id", "game_id"])
    df = df.sort_values(["player_id", "game_date", "game_id"]).reset_index(drop=True)
    logger.info("dropped %d duplicate player-game rows", before - len(df))

    out = PROCESSED_DIR / "player_logs.parquet"
    df.to_parquet(out, index=False)
    logger.info("wrote %d clean player-game rows -> %s", len(df), out)
    return df


if __name__ == "__main__":
    clean()
