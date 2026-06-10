"""The Odds API (https://the-odds-api.com) implementation of OddsProvider.

Free-tier notes (verified 2026-06-10):
  - 500 requests/month; a request costs len(markets) * len(regions).
  - Live player props ARE available (player_points/rebounds/assists/threes/PRA).
  - Historical odds are NOT available on the free tier (HTTP 401).

The client tracks remaining quota from the `x-requests-remaining` response
header so callers can budget the daily board.
"""
from __future__ import annotations

from typing import Any, Optional

import requests

from src.config import (
    ODDS_API_KEY,
    ODDS_BOOKMAKER,
    ODDS_MARKET_BY_STAT,
    ODDS_REGIONS,
    get_logger,
)
from src.odds.base import OddsProvider

logger = get_logger("odds.the_odds_api")

BASE_URL = "https://api.the-odds-api.com/v4"


class TheOddsAPIError(RuntimeError):
    pass


class TheOddsAPIProvider(OddsProvider):
    def __init__(
        self,
        api_key: Optional[str] = None,
        regions: Optional[str] = None,
        bookmaker: Optional[str] = None,
        timeout: int = 20,
    ) -> None:
        self.api_key = api_key or ODDS_API_KEY
        if not self.api_key:
            raise TheOddsAPIError("ODDS_API_KEY is not set (check your .env).")
        self.regions = regions or ODDS_REGIONS
        self.bookmaker = bookmaker or ODDS_BOOKMAKER
        self.timeout = timeout
        self.requests_remaining: Optional[int] = None
        self.requests_used: Optional[int] = None

    # -- low-level request --------------------------------------------------
    def _get(self, path: str, params: dict[str, Any]) -> Any:
        params = {**params, "apiKey": self.api_key}
        resp = requests.get(f"{BASE_URL}{path}", params=params, timeout=self.timeout)

        rem = resp.headers.get("x-requests-remaining")
        used = resp.headers.get("x-requests-used")
        if rem is not None:
            self.requests_remaining = int(rem)
        if used is not None:
            self.requests_used = int(used)

        if resp.status_code != 200:
            raise TheOddsAPIError(
                f"{resp.status_code} on {path}: {resp.text[:200]}"
            )
        if self.requests_remaining is not None:
            logger.info("quota remaining: %s", self.requests_remaining)
        return resp.json()

    # -- public API ---------------------------------------------------------
    def get_sports(self) -> list[dict[str, Any]]:
        return self._get("/sports/", {})  # free, does not cost a request

    def get_events(self, sport: str = "basketball_nba") -> list[dict[str, Any]]:
        return self._get(f"/sports/{sport}/events/", {})  # free

    def get_game_odds(self, sport: str = "basketball_nba") -> list[dict[str, Any]]:
        raw = self._get(
            f"/sports/{sport}/odds/",
            {"regions": self.regions, "markets": "spreads,totals", "oddsFormat": "american"},
        )
        return self._normalize_game_odds(raw)

    def get_player_props(
        self,
        event_id: str,
        stats: list[str],
        sport: str = "basketball_nba",
    ) -> list[dict[str, Any]]:
        markets = [ODDS_MARKET_BY_STAT[s] for s in stats if s in ODDS_MARKET_BY_STAT]
        if not markets:
            return []
        raw = self._get(
            f"/sports/{sport}/events/{event_id}/odds/",
            {
                "regions": self.regions,
                "markets": ",".join(markets),
                "oddsFormat": "american",
            },
        )
        return self._normalize_props(raw)

    # -- normalization ------------------------------------------------------
    @staticmethod
    def _game_date(commence_time: str) -> str:
        # commence_time is ISO UTC, e.g. "2026-06-11T00:40:00Z"
        return commence_time[:10]

    def _normalize_props(self, raw: dict[str, Any]) -> list[dict[str, Any]]:
        market_to_stat = {v: k for k, v in ODDS_MARKET_BY_STAT.items()}
        commence = raw.get("commence_time", "")
        base = {
            "event_id": raw.get("id"),
            "commence_time": commence,
            "game_date": self._game_date(commence),
            "home_team": raw.get("home_team"),
            "away_team": raw.get("away_team"),
        }
        # Collect over/under per (bookmaker, player, stat) into one row each.
        rows: dict[tuple, dict[str, Any]] = {}
        for book in raw.get("bookmakers", []):
            book_key = book.get("key")
            if self.bookmaker and book_key != self.bookmaker:
                continue
            for market in book.get("markets", []):
                stat = market_to_stat.get(market.get("key"))
                if stat is None:
                    continue
                for outcome in market.get("outcomes", []):
                    player = outcome.get("description")
                    side = (outcome.get("name") or "").lower()
                    key = (book_key, player, stat)
                    row = rows.setdefault(
                        key,
                        {
                            **base,
                            "bookmaker": book_key,
                            "player": player,
                            "stat": stat,
                            "line": outcome.get("point"),
                            "over_price": None,
                            "under_price": None,
                        },
                    )
                    if side == "over":
                        row["over_price"] = outcome.get("price")
                        row["line"] = outcome.get("point")
                    elif side == "under":
                        row["under_price"] = outcome.get("price")
        return list(rows.values())

    def _normalize_game_odds(self, raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for game in raw:
            commence = game.get("commence_time", "")
            home, away = game.get("home_team"), game.get("away_team")
            rec = {
                "event_id": game.get("id"),
                "commence_time": commence,
                "game_date": self._game_date(commence),
                "home_team": home,
                "away_team": away,
                "bookmaker": None,
                "home_spread": None,
                "away_spread": None,
                "total": None,
            }
            for book in game.get("bookmakers", []):
                if self.bookmaker and book.get("key") != self.bookmaker:
                    continue
                rec["bookmaker"] = book.get("key")
                for market in book.get("markets", []):
                    if market.get("key") == "spreads":
                        for o in market.get("outcomes", []):
                            if o.get("name") == home:
                                rec["home_spread"] = o.get("point")
                            elif o.get("name") == away:
                                rec["away_spread"] = o.get("point")
                    elif market.get("key") == "totals":
                        outs = market.get("outcomes", [])
                        if outs:
                            rec["total"] = outs[0].get("point")
            out.append(rec)
        return out
