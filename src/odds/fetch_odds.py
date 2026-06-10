"""Fetch and snapshot today's NBA odds.

Two outputs, appended to dated Parquet files under data/odds/ so that over time
we accumulate our own historical line store (the free tier can't sell us one):

    data/odds/player_props_YYYY-MM-DD.parquet
    data/odds/game_odds_YYYY-MM-DD.parquet

Quota-aware: player props cost (n_markets * n_regions) per event, so by default
we fetch only the stats requested and warn before large slates.

Usage:
    python -m src.odds.fetch_odds                      # all stats, all events
    python -m src.odds.fetch_odds --stats points,pra   # subset of stats
    python -m src.odds.fetch_odds --max-events 3        # cap quota spend
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone

import pandas as pd

from src.config import ODDS_DIR, STAT_TARGETS, get_logger
from src.odds.the_odds_api import TheOddsAPIProvider

logger = get_logger("odds.fetch")


def fetch_snapshot(stats: list[str], max_events: int | None) -> dict[str, pd.DataFrame]:
    provider = TheOddsAPIProvider()
    snapshot_ts = datetime.now(timezone.utc).isoformat()

    events = provider.get_events()
    logger.info("found %d NBA events", len(events))
    if max_events is not None:
        events = events[:max_events]

    prop_cost = len(stats) * len(provider.regions.split(","))
    logger.info(
        "fetching %d stat markets for %d events (~%d request credits)",
        len(stats), len(events), prop_cost * len(events),
    )

    game_odds = provider.get_game_odds()

    prop_rows: list[dict] = []
    for ev in events:
        rows = provider.get_player_props(ev["id"], stats)
        prop_rows.extend(rows)
        logger.info(
            "  %s @ %s -> %d prop rows",
            ev.get("away_team"), ev.get("home_team"), len(rows),
        )

    props_df = pd.DataFrame(prop_rows)
    games_df = pd.DataFrame(game_odds)
    for df in (props_df, games_df):
        if not df.empty:
            df["snapshot_ts"] = snapshot_ts
    logger.info("quota remaining after snapshot: %s", provider.requests_remaining)
    return {"props": props_df, "games": games_df}


def save_snapshot(snapshot: dict[str, pd.DataFrame]) -> None:
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if not snapshot["props"].empty:
        path = ODDS_DIR / f"player_props_{date_str}.parquet"
        snapshot["props"].to_parquet(path, index=False)
        logger.info("wrote %d prop rows -> %s", len(snapshot["props"]), path)
    if not snapshot["games"].empty:
        path = ODDS_DIR / f"game_odds_{date_str}.parquet"
        snapshot["games"].to_parquet(path, index=False)
        logger.info("wrote %d game rows -> %s", len(snapshot["games"]), path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Snapshot today's NBA odds.")
    parser.add_argument(
        "--stats",
        default=",".join(STAT_TARGETS),
        help="Comma-separated stats to fetch (points,rebounds,assists,threes,pra).",
    )
    parser.add_argument(
        "--max-events", type=int, default=None, help="Cap number of events (quota control)."
    )
    args = parser.parse_args()
    stats = [s.strip() for s in args.stats.split(",") if s.strip()]
    snapshot = fetch_snapshot(stats, args.max_events)
    save_snapshot(snapshot)


if __name__ == "__main__":
    main()
