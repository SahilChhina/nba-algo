"""Regression metrics and error breakdowns (PRD section 13.1).

MAE is the primary metric (interpretable: "off by 4.1 points on average").
We also report RMSE, bias (mean signed error), median absolute error, and R^2.
All functions ignore rows where either prediction or actual is NaN, so a baseline
that can't score a row (e.g. a player's first game has no season average) is
evaluated only on the rows it can actually predict.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def regression_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float]:
    """MAE, RMSE, bias, median AE, R^2, and coverage (fraction of rows scored)."""
    y_true = pd.to_numeric(y_true, errors="coerce")
    y_pred = pd.to_numeric(y_pred, errors="coerce")
    mask = y_true.notna() & y_pred.notna()
    n = int(mask.sum())
    total = len(y_true)
    if n == 0:
        return {"n": 0, "coverage": 0.0, "mae": np.nan, "rmse": np.nan,
                "bias": np.nan, "median_ae": np.nan, "r2": np.nan}

    err = (y_pred[mask] - y_true[mask]).to_numpy()
    abs_err = np.abs(err)
    yt = y_true[mask].to_numpy()

    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    return {
        "n": n,
        "coverage": n / total if total else 0.0,
        "mae": float(abs_err.mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "bias": float(err.mean()),
        "median_ae": float(np.median(abs_err)),
        "r2": r2,
    }


def error_breakdown(
    df: pd.DataFrame, y_true_col: str, y_pred_col: str, by: str
) -> pd.DataFrame:
    """MAE/RMSE/bias grouped by a column (e.g. season_type, home_game, month)."""
    rows = []
    for key, g in df.groupby(by, dropna=False):
        m = regression_metrics(g[y_true_col], g[y_pred_col])
        rows.append({by: key, **m})
    return pd.DataFrame(rows).sort_values(by).reset_index(drop=True)
