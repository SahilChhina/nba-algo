"""Phase 4 orchestrator: evaluate baseline models on a time-based holdout.

Reads the feature table, holds out the most recent slice of the season (no random
split — PRD 13.3), scores every baseline per stat, and writes:

    reports/baseline_metrics.csv      # one row per (stat, baseline)
    reports/baseline_predictions.parquet  # eval rows + each baseline's prediction

Run:
    python -m src.models.run_baselines --holdout-frac 0.2
    python -m src.models.run_baselines --arima            # add ARIMA (slow)
"""
from __future__ import annotations

import argparse

import pandas as pd

from src.config import FEATURES_DIR, REPORTS_DIR, get_logger
from src.evaluation.metrics import regression_metrics
from src.models.baseline_models import (
    STAT_PREFIX,
    arima_predictions,
    baseline_predictions,
)

logger = get_logger("models.run_baselines")

SIMPLE_BASELINES = ["season", "l5", "l10", "l20", "weighted"]


def _time_holdout(df: pd.DataFrame, frac: float) -> pd.Index:
    """Return the index of the most-recent `frac` of games by date (the eval set)."""
    cutoff = df["game_date"].quantile(1.0 - frac)
    eval_idx = df.index[df["game_date"] >= cutoff]
    logger.info("holdout cutoff=%s  eval rows=%d / %d", cutoff.date(), len(eval_idx), len(df))
    return eval_idx


def run(holdout_frac: float = 0.2, with_arima: bool = False) -> pd.DataFrame:
    df = pd.read_parquet(FEATURES_DIR / "feature_table.parquet")
    df = df.sort_values(["game_date", "player_id", "game_id"]).reset_index(drop=True)

    eval_idx = _time_holdout(df, holdout_frac)
    eval_df = df.loc[eval_idx].copy()

    metric_rows = []
    pred_store = eval_df[["player_id", "player_name", "team", "opponent",
                          "game_id", "game_date", "season_type"]].copy()

    for stat in STAT_PREFIX:
        target = f"target_{stat}"
        y = eval_df[target]

        preds = baseline_predictions(eval_df, stat)
        for name in SIMPLE_BASELINES:
            pred_store[f"{stat}__{name}"] = preds[name].values
            m = regression_metrics(y, preds[name])
            metric_rows.append({"stat": stat, "baseline": name, **m})

        if with_arima:
            logger.info("fitting ARIMA for %s (this is slow)...", stat)
            # Pass the FULL table so each player's prior history is intact, then
            # keep only the eval rows for scoring.
            arima_full = arima_predictions(df, stat)
            arima_eval = arima_full.loc[eval_idx]
            pred_store[f"{stat}__arima"] = arima_eval.values
            m = regression_metrics(y, arima_eval)
            metric_rows.append({"stat": stat, "baseline": "arima", **m})

    metrics = pd.DataFrame(metric_rows)
    metrics = metrics.sort_values(["stat", "mae"]).reset_index(drop=True)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(REPORTS_DIR / "baseline_metrics.csv", index=False)
    pred_store.to_parquet(REPORTS_DIR / "baseline_predictions.parquet", index=False)
    logger.info("wrote baseline_metrics.csv (%d rows) and baseline_predictions.parquet",
                len(metrics))

    # Best (lowest-MAE) baseline per stat -> the bar XGBoost must beat.
    best = metrics.loc[metrics.groupby("stat")["mae"].idxmin()]
    logger.info("best baseline per stat (by MAE):\n%s",
                best[["stat", "baseline", "mae", "rmse", "bias"]].to_string(index=False))
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout-frac", type=float, default=0.2)
    ap.add_argument("--arima", action="store_true", help="include ARIMA baseline (slow)")
    args = ap.parse_args()
    run(holdout_frac=args.holdout_frac, with_arima=args.arima)
