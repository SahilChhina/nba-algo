"""Two-stage XGBoost projection model with quantile confidence bands.

Locked design (memory: CourtEdge decisions, 2026-06-10):

  Stage 1  predict MINUTES the player will get (regression).
  Stage 2  predict each counting stat as a PER-MINUTE RATE using a Poisson model
           with log(minutes) as an exposure offset, then scale by the stage-1
           minutes to get the count:  count = minutes * rate.
  PRA      is the SUM of the points / rebounds / assists point estimates.
  Bands    asymmetric q15 / q85 from XGBoost quantile regressors per stat.

Why Poisson + exposure: counting stats are non-negative counts whose variance
grows with the mean, and tying production to minutes lets the model reason about
"rate per minute" separately from "how long they play" — exactly how a blowout
or a back-to-back changes a line. Training uses ACTUAL minutes as the exposure
(a post-game label, fine for fitting); inference substitutes the stage-1
predicted minutes, so no current-game info leaks into a real prediction.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from src.config import MODELS_DIR, get_logger

logger = get_logger("models.two_stage")

COMPONENT_STATS = ["points", "rebounds", "assists", "threes"]
PRA_PARTS = ["points", "rebounds", "assists"]
ALL_STATS = ["points", "rebounds", "assists", "threes", "pra"]
QUANTILES = [0.15, 0.85]

_MINUTES_PARAMS = {
    "objective": "reg:squarederror",
    "eta": 0.05, "max_depth": 5, "subsample": 0.8,
    "colsample_bytree": 0.8, "min_child_weight": 5, "tree_method": "hist",
}
_RATE_PARAMS = {
    "objective": "count:poisson", "eta": 0.05, "max_depth": 5,
    "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 5,
    "tree_method": "hist", "max_delta_step": 0.7,  # stabilizes Poisson
}
_QUANTILE_PARAMS = {
    "objective": "reg:quantileerror", "quantile_alpha": QUANTILES,
    "eta": 0.05, "max_depth": 5, "subsample": 0.8,
    "colsample_bytree": 0.8, "min_child_weight": 5, "tree_method": "hist",
}
_NUM_ROUNDS = 400
_EARLY_STOP = 30


class TwoStageModel:
    def __init__(self) -> None:
        self.minutes_model: xgb.Booster | None = None
        self.rate_models: dict[str, xgb.Booster] = {}
        self.quantile_models: dict[str, xgb.Booster] = {}
        self.feature_cols: list[str] = []

    # ----------------------------- training ------------------------------
    def fit(
        self,
        X_train: pd.DataFrame, train: pd.DataFrame,
        X_valid: pd.DataFrame, valid: pd.DataFrame,
    ) -> "TwoStageModel":
        self.feature_cols = list(X_train.columns)
        mins_tr = train["minutes"].to_numpy(dtype="float64")
        mins_va = valid["minutes"].to_numpy(dtype="float64")

        # --- Stage 1: minutes ---
        dtr = xgb.DMatrix(X_train, label=mins_tr, feature_names=self.feature_cols)
        dva = xgb.DMatrix(X_valid, label=mins_va, feature_names=self.feature_cols)
        self.minutes_model = xgb.train(
            _MINUTES_PARAMS, dtr, _NUM_ROUNDS, evals=[(dva, "valid")],
            early_stopping_rounds=_EARLY_STOP, verbose_eval=False,
        )
        logger.info("minutes model: best_iter=%d", self.minutes_model.best_iteration)

        # --- Stage 2: per-minute Poisson rate per component stat ---
        log_mins_tr = np.log(np.clip(mins_tr, 1.0, None))
        log_mins_va = np.log(np.clip(mins_va, 1.0, None))
        for stat in COMPONENT_STATS:
            y_tr = train[f"target_{stat}"].to_numpy(dtype="float64")
            y_va = valid[f"target_{stat}"].to_numpy(dtype="float64")
            d_tr = xgb.DMatrix(X_train, label=y_tr, base_margin=log_mins_tr,
                               feature_names=self.feature_cols)
            d_va = xgb.DMatrix(X_valid, label=y_va, base_margin=log_mins_va,
                               feature_names=self.feature_cols)
            self.rate_models[stat] = xgb.train(
                _RATE_PARAMS, d_tr, _NUM_ROUNDS, evals=[(d_va, "valid")],
                early_stopping_rounds=_EARLY_STOP, verbose_eval=False,
            )
            logger.info("rate model[%s]: best_iter=%d", stat,
                        self.rate_models[stat].best_iteration)

        # --- Quantile band models (direct on each stat's count) ---
        for stat in ALL_STATS:
            y_tr = train[f"target_{stat}"].to_numpy(dtype="float64")
            y_va = valid[f"target_{stat}"].to_numpy(dtype="float64")
            d_tr = xgb.DMatrix(X_train, label=y_tr, feature_names=self.feature_cols)
            d_va = xgb.DMatrix(X_valid, label=y_va, feature_names=self.feature_cols)
            self.quantile_models[stat] = xgb.train(
                _QUANTILE_PARAMS, d_tr, _NUM_ROUNDS, evals=[(d_va, "valid")],
                early_stopping_rounds=_EARLY_STOP, verbose_eval=False,
            )
            logger.info("quantile model[%s]: best_iter=%d", stat,
                        self.quantile_models[stat].best_iteration)
        return self

    # ----------------------------- inference -----------------------------
    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return point estimate + q15/q85 band for every stat, plus pred_minutes."""
        d = xgb.DMatrix(X, feature_names=self.feature_cols)
        pred_minutes = np.clip(self.minutes_model.predict(d), 0.0, None)
        log_mins = np.log(np.clip(pred_minutes, 1.0, None))

        out = pd.DataFrame(index=X.index)
        out["pred_minutes"] = pred_minutes

        # Component point estimates via predicted-minutes exposure.
        d_off = xgb.DMatrix(X, base_margin=log_mins, feature_names=self.feature_cols)
        comp = {}
        for stat in COMPONENT_STATS:
            comp[stat] = np.clip(self.rate_models[stat].predict(d_off), 0.0, None)
            out[f"{stat}_pred"] = comp[stat]
        # PRA point estimate = sum of components.
        out["pra_pred"] = sum(comp[s] for s in PRA_PARTS)

        # Quantile bands (q15, q85) per stat.
        for stat in ALL_STATS:
            q = self.quantile_models[stat].predict(d)  # shape (n, 2)
            lo = np.clip(np.minimum(q[:, 0], q[:, 1]), 0.0, None)
            hi = np.clip(np.maximum(q[:, 0], q[:, 1]), 0.0, None)
            out[f"{stat}_low"] = lo
            out[f"{stat}_high"] = hi
        return out

    # ----------------------------- persistence ---------------------------
    def save(self, directory: Path = MODELS_DIR) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.minutes_model.save_model(str(directory / "minutes.json"))
        for stat, m in self.rate_models.items():
            m.save_model(str(directory / f"rate_{stat}.json"))
        for stat, m in self.quantile_models.items():
            m.save_model(str(directory / f"quantile_{stat}.json"))
        (directory / "feature_cols.json").write_text(json.dumps(self.feature_cols))
        logger.info("saved two-stage model -> %s", directory)

    @classmethod
    def load(cls, directory: Path = MODELS_DIR) -> "TwoStageModel":
        m = cls()
        m.feature_cols = json.loads((directory / "feature_cols.json").read_text())
        m.minutes_model = xgb.Booster(); m.minutes_model.load_model(str(directory / "minutes.json"))
        for stat in COMPONENT_STATS:
            b = xgb.Booster(); b.load_model(str(directory / f"rate_{stat}.json"))
            m.rate_models[stat] = b
        for stat in ALL_STATS:
            b = xgb.Booster(); b.load_model(str(directory / f"quantile_{stat}.json"))
            m.quantile_models[stat] = b
        return m
