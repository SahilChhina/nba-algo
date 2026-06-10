"""Phase 6: rolling (walk-forward) backtest — PRD section 13.3.

The single holdout in Phase 5 can be lucky or unlucky. Here we retrain the model
on an EXPANDING window and validate on the next calendar month, marching through
the season. This is the honest read on whether the model beats the baseline and
how it behaves as the regular season turns into the playoffs.

    train < month_1  -> validate month_1
    train < month_2  -> validate month_2
    ...

To avoid selecting the boosting rounds on the evaluation month (a subtle leak),
each fold carves an internal early-stopping tail from the END of its own train
window; the validation month is touched only for scoring.

Writes:
    reports/backtest_metrics.csv       # per (fold, stat) + pooled "ALL" rows
    reports/backtest_predictions.parquet
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.config import REPORTS_DIR, get_logger
from src.evaluation.metrics import regression_metrics
from src.models.baseline_models import baseline_predictions
from src.models.dataset import ALL_STATS, TARGET_COL, prepare_frame
from src.models.train import POINT_COL
from src.models.two_stage_xgb import QUANTILES, TwoStageModel

logger = get_logger("models.backtest")

ID_KEEP = ["player_id", "player_name", "team", "opponent", "game_id",
           "game_date", "season_type", "minutes"]


def _months(df: pd.DataFrame) -> list[pd.Period]:
    return sorted(df["game_date"].dt.to_period("M").unique())


def run(start_month: str = "2025-01", es_frac: float = 0.15) -> pd.DataFrame:
    df, feature_cols = prepare_frame()
    X_all = df[feature_cols].astype("float32")

    months = _months(df)
    start = pd.Period(start_month, freq="M")
    fold_months = [m for m in months if m >= start]
    logger.info("backtest folds (validation months): %s",
                ", ".join(str(m) for m in fold_months))

    all_preds = []
    for m in fold_months:
        m_start = m.to_timestamp(how="start")
        m_end = (m + 1).to_timestamp(how="start")
        train_mask = df["game_date"] < m_start
        fold_mask = (df["game_date"] >= m_start) & (df["game_date"] < m_end)
        if train_mask.sum() < 2000 or fold_mask.sum() == 0:
            logger.info("skip %s (train=%d fold=%d)", m, train_mask.sum(), fold_mask.sum())
            continue

        train_df = df[train_mask]
        # internal early-stop tail = most recent es_frac of the train window
        es_cut = train_df["game_date"].quantile(1.0 - es_frac)
        core = train_df[train_df["game_date"] < es_cut]
        es = train_df[train_df["game_date"] >= es_cut]
        fold_df = df[fold_mask]

        model = TwoStageModel().fit(
            X_all.loc[core.index], core, X_all.loc[es.index], es
        )
        preds = model.predict(X_all.loc[fold_df.index])
        base = {s: baseline_predictions(fold_df, s)["weighted"].values for s in ALL_STATS}

        rec = fold_df[ID_KEEP].copy()
        rec["fold"] = str(m)
        rec["pred_minutes"] = preds["pred_minutes"].values
        for stat in ALL_STATS:
            rec[f"{stat}__actual"] = fold_df[TARGET_COL[stat]].values
            rec[f"{stat}__point"] = preds[POINT_COL[stat]].values
            rec[f"{stat}__low"] = preds[f"{stat}_low"].values
            rec[f"{stat}__high"] = preds[f"{stat}_high"].values
            rec[f"{stat}__baseline"] = base[stat]
        all_preds.append(rec)
        logger.info("fold %s done: train=%d fold=%d", m, len(train_df), len(fold_df))

    preds_df = pd.concat(all_preds, ignore_index=True)
    metrics = _metrics(preds_df)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(REPORTS_DIR / "backtest_metrics.csv", index=False)
    preds_df.to_parquet(REPORTS_DIR / "backtest_predictions.parquet", index=False)

    band_target = QUANTILES[1] - QUANTILES[0]
    pooled = metrics[metrics["fold"] == "ALL"]
    logger.info("pooled walk-forward results (band target=%.2f):\n%s",
                band_target,
                pooled[["stat", "n", "mae", "baseline_mae", "improvement_pct",
                        "band_coverage", "bias"]].round(3).to_string(index=False))
    logger.info("wrote backtest_metrics.csv + backtest_predictions.parquet")
    return metrics


def _metrics(preds_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    folds = list(dict.fromkeys(preds_df["fold"])) + ["ALL"]
    for fold in folds:
        sub = preds_df if fold == "ALL" else preds_df[preds_df["fold"] == fold]
        for stat in ALL_STATS:
            a = sub[f"{stat}__actual"]
            pt = sub[f"{stat}__point"]
            m = regression_metrics(a, pt)
            bm = regression_metrics(a, sub[f"{stat}__baseline"])["mae"]
            cov = float(((a >= sub[f"{stat}__low"]) & (a <= sub[f"{stat}__high"])).mean())
            imp = (bm - m["mae"]) / bm * 100 if bm else np.nan
            rows.append({
                "fold": fold, "stat": stat, "n": m["n"],
                "mae": m["mae"], "rmse": m["rmse"], "bias": m["bias"], "r2": m["r2"],
                "baseline_mae": bm, "improvement_pct": imp, "band_coverage": cov,
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-month", default="2025-01")
    args = ap.parse_args()
    run(start_month=args.start_month)
