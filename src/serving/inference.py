"""Build leakage-safe features for UPCOMING games (no box score exists yet).

The training feature table only has rows for games that already happened. To
project tonight's slate we must produce the same feature columns for games with
no result. The safe, skew-free way is to reuse the exact training feature
functions: we append a synthetic row per upcoming player (and two synthetic
team rows per game) with empty box-score stats, run the identical pipeline, and
then extract just the upcoming rows. Because every rolling/expanding stat is
shift(1)-based, the upcoming row's features are computed purely from that
player's (and team's) PRIOR real games — exactly what we want at prediction time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR, get_logger
from src.features.matchup_features import add_matchup_diffs, add_matchup_features
from src.features.opponent_features import add_opponent_features
from src.features.rest_features import add_rest_and_context
from src.features.rolling_features import (
    SUPPORT_STATS,
    TARGET_STATS,
    add_form_deltas,
    add_rolling_features,
)
from src.features.usage_features import add_usage_proxy

logger = get_logger("serving.inference")

ROLL_STATS = TARGET_STATS + SUPPORT_STATS + ["usage_proxy"]

# Box-score columns set to NaN on synthetic rows (unknown pre-game).
PLAYER_BOX_COLS = [
    "minutes", "points", "rebounds", "assists", "threes_made", "threes_att",
    "fgm", "fga", "ftm", "fta", "oreb", "dreb", "steals", "blocks",
    "turnovers", "fouls", "plus_minus", "win_loss", "pra",
]


def _augment_team_logs(team_logs: pd.DataFrame, slate: pd.DataFrame) -> pd.DataFrame:
    """Append two synthetic team rows (both sides) per upcoming game so the
    opponent/rest/season-to-date team features have a row to attach to."""
    rows = []
    games = slate.drop_duplicates("game_id")
    for _, g in games.iterrows():
        for team, opp, home in [
            (g["team"], g["opponent"], g["home_game"]),
            (g["opponent"], g["team"], 1 - int(g["home_game"])),
        ]:
            rec = {c: np.nan for c in team_logs.columns}
            rec.update({
                "team": team, "opponent": opp, "home_game": int(home),
                "game_id": g["game_id"], "game_date": g["game_date"],
                "season": g["season"], "season_type": g["season_type"],
            })
            rows.append(rec)
    add = pd.DataFrame(rows)[team_logs.columns]
    return pd.concat([team_logs, add], ignore_index=True)


def build_inference_features(
    slate: pd.DataFrame, feature_cols: list[str],
    player_logs: pd.DataFrame | None = None,
    team_logs: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (slate_with_ids, X) where X has exactly `feature_cols` as float32.

    `slate` must have: player_id, player_name, player_name_norm, team_id, team,
    opponent, game_id, game_date, season, season_type, home_game.
    """
    if player_logs is None:
        player_logs = pd.read_parquet(PROCESSED_DIR / "player_logs.parquet")
    if team_logs is None:
        team_logs = pd.read_parquet(PROCESSED_DIR / "team_logs.parquet")

    slate = slate.copy()
    slate["game_date"] = pd.to_datetime(slate["game_date"])

    pids = slate["player_id"].unique()
    hist = player_logs[player_logs["player_id"].isin(pids)].copy()

    synth = slate.copy()
    for c in PLAYER_BOX_COLS:
        synth[c] = np.nan
    combined = pd.concat([hist, synth], ignore_index=True)
    combined = combined.sort_values(
        ["player_id", "game_date", "game_id"]
    ).reset_index(drop=True)

    teams_aug = _augment_team_logs(team_logs, slate)

    df = add_usage_proxy(combined)
    df = add_rolling_features(df, ROLL_STATS)
    df = add_form_deltas(df)
    df = add_matchup_features(df)
    df = add_matchup_diffs(df)
    df = add_rest_and_context(df, teams_aug)
    df = add_opponent_features(df, teams_aug)

    out = df[df["game_id"].isin(slate["game_id"])].copy()
    out = out.sort_values(["player_id", "game_id"]).reset_index(drop=True)

    missing = [c for c in feature_cols if c not in out.columns]
    for c in missing:
        out[c] = np.nan
    if missing:
        logger.warning("inference missing %d feature cols (filled NaN): %s",
                       len(missing), missing[:5])

    X = out[feature_cols].apply(pd.to_numeric, errors="coerce").astype("float32")
    logger.info("built inference features for %d slate rows", len(out))
    return out, X
