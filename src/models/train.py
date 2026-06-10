"""Phase 5 orchestrator: train the two-stage model and grade it vs baselines.

    python -m src.models.train --holdout-frac 0.2

Writes:
    models/*.json                         # trained boosters + feature list
    reports/model_metrics.csv             # per-stat MAE/RMSE/bias/R2 + band coverage
    reports/model_predictions.parquet     # holdout rows: actual, point, q15/q85
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.config import REPORTS_DIR, get_logger
from src.evaluation.metrics import regression_metrics
from src.models.dataset import ALL_STATS, TARGET_COL, load_dataset
from src.models.two_stage_xgb import QUANTILES, TwoStageModel

logger = get_logger("models.train")

# Point-estimate column produced by TwoStageModel.predict for each stat.
POINT_COL = {s: ("pra_pred" if s == "pra" else f"{s}_pred") for s in ALL_STATS}


def _band_coverage(actual: pd.Series, low: pd.Series, high: pd.Series) -> float:
    a = pd.to_numeric(actual, errors="coerce")
    inside = (a >= low) & (a <= high)
    return float(inside.mean())


def _baseline_bar() -> dict[str, float]:
    """Best (lowest) baseline MAE per stat from Phase 4, if available."""
    path = REPORTS_DIR / "baseline_metrics.csv"
    if not path.exists():
        return {}
    bm = pd.read_csv(path)
    return bm.loc[bm.groupby("stat")["mae"].idxmin()].set_index("stat")["mae"].to_dict()


def run(holdout_frac: float = 0.2) -> pd.DataFrame:
    ds = load_dataset(holdout_frac=holdout_frac)
    model = TwoStageModel().fit(ds.X("train"), ds.train, ds.X("valid"), ds.valid)
    model.save()

    preds = model.predict(ds.X("valid"))
    valid = ds.valid

    # Minutes diagnostic.
    mins_mae = float(np.abs(preds["pred_minutes"].to_numpy()
                            - valid["minutes"].to_numpy()).mean())
    logger.info("stage-1 minutes MAE = %.2f", mins_mae)

    bar = _baseline_bar()
    target_q_width = QUANTILES[1] - QUANTILES[0]  # expected band coverage ~0.70

    rows = []
    store = valid[["player_id", "player_name", "team", "opponent",
                   "game_id", "game_date", "season_type", "minutes"]].copy()
    store["pred_minutes"] = preds["pred_minutes"].values

    for stat in ALL_STATS:
        y = valid[TARGET_COL[stat]]
        point = preds[POINT_COL[stat]]
        low, high = preds[f"{stat}_low"], preds[f"{stat}_high"]

        m = regression_metrics(y, point)
        cov = _band_coverage(y, low, high)
        base = bar.get(stat, np.nan)
        improvement = (base - m["mae"]) / base * 100 if base and not np.isnan(base) else np.nan
        rows.append({
            "stat": stat, **{k: m[k] for k in ["mae", "rmse", "bias", "median_ae", "r2"]},
            "baseline_mae": base, "improvement_pct": improvement,
            "band_coverage": cov, "band_target": target_q_width,
        })

        store[f"{stat}__actual"] = y.values
        store[f"{stat}__point"] = point.values
        store[f"{stat}__low"] = low.values
        store[f"{stat}__high"] = high.values

    metrics = pd.DataFrame(rows)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(REPORTS_DIR / "model_metrics.csv", index=False)
    store.to_parquet(REPORTS_DIR / "model_predictions.parquet", index=False)

    logger.info("two-stage model vs baselines:\n%s", metrics.round(3).to_string(index=False))
    logger.info("wrote model_metrics.csv + model_predictions.parquet")
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout-frac", type=float, default=0.2)
    args = ap.parse_args()
    run(holdout_frac=args.holdout_frac)
