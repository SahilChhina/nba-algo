"""Swappable odds-provider interface.

The rest of the system depends only on this abstraction, so we can switch
providers (The Odds API, a scraped store, a CSV) without touching the model
or the board. A normalized player-prop row is a plain dict with these keys:

    event_id, commence_time, game_date, home_team, away_team, bookmaker,
    player, stat, line, over_price, under_price
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class OddsProvider(ABC):
    @abstractmethod
    def get_events(self, sport: str = "basketball_nba") -> list[dict[str, Any]]:
        """Upcoming/live events for a sport."""

    @abstractmethod
    def get_player_props(
        self,
        event_id: str,
        stats: list[str],
        sport: str = "basketball_nba",
    ) -> list[dict[str, Any]]:
        """Normalized player-prop rows for one event and a set of stat names."""

    @abstractmethod
    def get_game_odds(self, sport: str = "basketball_nba") -> list[dict[str, Any]]:
        """Game-level odds (spreads, totals) used for game-script features."""
