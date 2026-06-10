"""Phase 3 orchestrator: build the model-ready feature table.

Joins all feature groups onto the player game logs, separates pre-game features
from targets, and writes:

    data/features/feature_table.parquet   # ids + features + target_* columns
    data/features/feature_columns.json    # {id_cols, feature_cols, target_cols}

Any column that is part of the CURRENT game's box score is excluded from features
(only its leakage-safe rolling/matchup history is kept) to satisfy PRD section 12.
"""
from __future__ import annotations

import json

import pandas as pd

from src.config import FEATURES_DIR, PROCESSED_DIR, get_logger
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

logger = get_logger("features.build")

ID_COLS = [
    "player_id", "player_name", "player_name_norm", "team", "opponent",
    "game_id", "game_date", "season", "season_type", "home_game",
]
TARGET_MAP = {
    "target_points": "points",
    "target_rebounds": "rebounds",
    "target_assists": "assists",
    "target_threes": "threes_made",
    "target_pra": "pra",
}
# Current-game box-score columns that must NEVER be features (only their history is).
RAW_GAME_COLS = [
    "team_id", "minutes", "points", "rebounds", "assists", "threes_made",
    "threes_att", "fgm", "fga", "ftm", "fta", "oreb", "dreb", "steals",
    "blocks", "turnovers", "fouls", "plus_minus", "win_loss", "usage_proxy", "pra",
]


def build() -> pd.DataFrame:
    players = pd.read_parquet(PROCESSED_DIR / "player_logs.parquet")
    teams = pd.read_parquet(PROCESSED_DIR / "team_logs.parquet")
    logger.info("loaded %d player-games, %d team-games", len(players), len(teams))

    df = players.sort_values(["player_id", "game_date", "game_id"]).reset_index(drop=True)

    df = add_usage_proxy(df)
    roll_stats = TARGET_STATS + SUPPORT_STATS + ["usage_proxy"]
    df = add_rolling_features(df, roll_stats)
    df = add_form_deltas(df)
    df = add_matchup_features(df)
    df = add_matchup_diffs(df)
    df = add_rest_and_context(df, teams)
    df = add_opponent_features(df, teams)

    # Targets
    for tgt, src in TARGET_MAP.items():
        df[tgt] = df[src]

    target_cols = list(TARGET_MAP)
    feature_cols = [
        c for c in df.columns
        if c not in ID_COLS and c not in target_cols and c not in RAW_GAME_COLS
    ]

    ordered = ID_COLS + feature_cols + target_cols
    df = df[ordered]

    out = FEATURES_DIR / "feature_table.parquet"
    df.to_parquet(out, index=False)
    logger.info("wrote feature table: %d rows x %d cols (%d features) -> %s",
                len(df), df.shape[1], len(feature_cols), out)

    cols_meta = {"id_cols": ID_COLS, "feature_cols": feature_cols, "target_cols": target_cols}
    (FEATURES_DIR / "feature_columns.json").write_text(json.dumps(cols_meta, indent=2))
    logger.info("wrote feature_columns.json (%d features)", len(feature_cols))
    return df


if __name__ == "__main__":
    build()
