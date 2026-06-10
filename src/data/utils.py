"""Shared cleaning helpers: MATCHUP parsing, abbreviation/name standardization."""
from __future__ import annotations

import re
import unicodedata

import pandas as pd

# Historical -> current team abbreviation, so multi-season data lines up.
TEAM_ABBR_FIX = {
    "NOH": "NOP",
    "NOK": "NOP",
    "NJN": "BKN",
    "SEA": "OKC",
    "CHH": "CHA",
    "VAN": "MEM",
    "PHO": "PHX",  # nba_api is mostly PHX, normalize PHO just in case
}


def standardize_abbr(abbr: str) -> str:
    if not isinstance(abbr, str):
        return abbr
    a = abbr.strip().upper()
    return TEAM_ABBR_FIX.get(a, a)


def parse_matchup(matchup: str) -> tuple[str, str, int]:
    """Return (team, opponent, home_game) from an nba_api MATCHUP string.

    "BOS vs. NYK" -> ("BOS", "NYK", 1)   # home
    "LAL @ MIN"   -> ("LAL", "MIN", 0)   # away
    """
    if not isinstance(matchup, str):
        return ("", "", 0)
    if " vs. " in matchup:
        team, opp = matchup.split(" vs. ")
        home = 1
    elif " @ " in matchup:
        team, opp = matchup.split(" @ ")
        home = 0
    else:
        parts = re.split(r"\s+", matchup.strip())
        team, opp, home = (parts[0], parts[-1], 0)
    return (standardize_abbr(team), standardize_abbr(opp), home)


def normalize_player_name(name: str) -> str:
    """Strip accents and collapse whitespace so names join across sources.

    "Luka Dončić" -> "Luka Doncic". Used to match nba_api names to odds-feed
    player descriptions.
    """
    if not isinstance(name, str):
        return name
    nfkd = unicodedata.normalize("NFKD", name)
    ascii_name = "".join(c for c in nfkd if not unicodedata.combining(c))
    ascii_name = ascii_name.replace(".", "").replace("'", "")
    return re.sub(r"\s+", " ", ascii_name).strip()


def add_season_from_id(df: pd.DataFrame) -> pd.DataFrame:
    """SEASON_ID like '22024' -> season start year 2024 (the '2' prefix = reg)."""
    if "SEASON_ID" in df.columns:
        df["season_start_year"] = df["SEASON_ID"].astype(str).str[-4:].astype(int)
    return df
