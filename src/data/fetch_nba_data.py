"""Phase 1 ingestion: pull NBA player + team game logs from nba_api.

Saves raw Parquet files under data/raw/. We pull both Regular Season and
Playoffs so the model can learn playoff-specific context (rotations tighten,
pace slows) per the PRD's playoff requirement.

Outputs:
    data/raw/player_logs_{season}.parquet     # one row per player per game
    data/raw/team_logs_basic_{season}.parquet  # one row per team per game
    data/raw/team_logs_adv_{season}.parquet    # advanced: pace, ortg, drtg

Usage:
    python -m src.data.fetch_nba_data --seasons 2023-24,2024-25
"""
from __future__ import annotations

import argparse
import time

import pandas as pd
from nba_api.stats.endpoints import leaguegamelog, teamgamelogs
from tenacity import retry, stop_after_attempt, wait_exponential

from src.config import RAW_DIR, get_logger

logger = get_logger("data.fetch")

# nba_api can be flaky / rate-limited; pause between calls and use real headers.
REQUEST_TIMEOUT = 60
SLEEP_BETWEEN = 1.0
SEASON_TYPES = ["Regular Season", "Playoffs"]


@retry(stop=stop_after_attempt(4), wait=wait_exponential(multiplier=2, min=2, max=30))
def _league_game_log(season: str, season_type: str, p_or_t: str) -> pd.DataFrame:
    df = leaguegamelog.LeagueGameLog(
        season=season,
        season_type_all_star=season_type,
        player_or_team_abbreviation=p_or_t,
        timeout=REQUEST_TIMEOUT,
    ).get_data_frames()[0]
    time.sleep(SLEEP_BETWEEN)
    return df


@retry(stop=stop_after_attempt(4), wait=wait_exponential(multiplier=2, min=2, max=30))
def _team_advanced(season: str, season_type: str) -> pd.DataFrame:
    df = teamgamelogs.TeamGameLogs(
        season_nullable=season,
        season_type_nullable=season_type,
        measure_type_player_game_logs_nullable="Advanced",
        timeout=REQUEST_TIMEOUT,
    ).get_data_frames()[0]
    time.sleep(SLEEP_BETWEEN)
    return df


def _concat_season_types(fetch_fn, season: str, label: str) -> pd.DataFrame:
    frames = []
    for st in SEASON_TYPES:
        try:
            df = fetch_fn(season, st)
            if df is not None and not df.empty:
                df["season_type"] = st
                frames.append(df)
                logger.info("  %s %s %s: %d rows", season, label, st, len(df))
        except Exception as exc:  # noqa: BLE001 - log and continue to next type
            logger.warning("  %s %s %s failed: %s", season, label, st, exc)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def fetch_season(season: str) -> None:
    logger.info("=== fetching season %s ===", season)

    players = _concat_season_types(
        lambda s, st: _league_game_log(s, st, "P"), season, "player logs"
    )
    if not players.empty:
        path = RAW_DIR / f"player_logs_{season}.parquet"
        players.to_parquet(path, index=False)
        logger.info("wrote %d player-game rows -> %s", len(players), path)

    teams = _concat_season_types(
        lambda s, st: _league_game_log(s, st, "T"), season, "team logs"
    )
    if not teams.empty:
        path = RAW_DIR / f"team_logs_basic_{season}.parquet"
        teams.to_parquet(path, index=False)
        logger.info("wrote %d team-game rows -> %s", len(teams), path)

    adv = _concat_season_types(_team_advanced, season, "team advanced")
    if not adv.empty:
        path = RAW_DIR / f"team_logs_adv_{season}.parquet"
        adv.to_parquet(path, index=False)
        logger.info("wrote %d team-advanced rows -> %s", len(adv), path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch NBA player/team game logs.")
    parser.add_argument(
        "--seasons",
        default="2024-25",
        help="Comma-separated seasons in nba_api format, e.g. 2023-24,2024-25.",
    )
    args = parser.parse_args()
    seasons = [s.strip() for s in args.seasons.split(",") if s.strip()]
    for season in seasons:
        fetch_season(season)
    logger.info("done.")


if __name__ == "__main__":
    main()
