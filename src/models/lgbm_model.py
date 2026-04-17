"""LightGBM volatility model with Optuna hyperparameter search (time-series CV)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd

from src.config import CONFIG
from src.data.splits import expanding_window_folds
from src.evaluation.metrics import mae
from src.features.engineering import CATEGORICAL_FEATURES, FEATURE_COLUMNS

logger = logging.getLogger(__name__)


def _to_lgb_frame(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for col in CATEGORICAL_FEATURES:
        if col in X.columns:
            X[col] = X[col].astype("category")
    return X


@dataclass
class FittedLgbm:
    model: lgb.Booster
    best_params: dict[str, Any]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X = _to_lgb_frame(X[FEATURE_COLUMNS])
        return np.asarray(self.model.predict(X), dtype=float)


def _base_params(seed: int = CONFIG.seed) -> dict[str, Any]:
    return {
        "objective": "regression_l1",
        "metric": "mae",
        "learning_rate": CONFIG.lgbm.learning_rate,
        "verbosity": -1,
        "random_state": seed,
        "n_jobs": -1,
    }


def _cv_mae(
    train_df: pd.DataFrame, params: dict[str, Any], n_folds: int, num_boost_round: int
) -> float:
    scores: list[float] = []
    for tr_idx, va_idx in expanding_window_folds(train_df, n_folds=n_folds):
        tr = train_df.loc[tr_idx]
        va = train_df.loc[va_idx]
        dtrain = lgb.Dataset(
            _to_lgb_frame(tr[FEATURE_COLUMNS]),
            label=tr["target"].to_numpy(),
            categorical_feature=CATEGORICAL_FEATURES,
            free_raw_data=False,
        )
        dval = lgb.Dataset(
            _to_lgb_frame(va[FEATURE_COLUMNS]),
            label=va["target"].to_numpy(),
            categorical_feature=CATEGORICAL_FEATURES,
            reference=dtrain,
            free_raw_data=False,
        )
        booster = lgb.train(
            params,
            dtrain,
            num_boost_round=num_boost_round,
            valid_sets=[dval],
            callbacks=[
                lgb.early_stopping(CONFIG.lgbm.early_stopping_rounds, verbose=False),
                lgb.log_evaluation(0),
            ],
        )
        preds = booster.predict(_to_lgb_frame(va[FEATURE_COLUMNS]))
        scores.append(mae(va["target"].to_numpy(), np.asarray(preds, dtype=float)))
    return float(np.mean(scores))


def tune_lgbm(train_df: pd.DataFrame) -> dict[str, Any]:
    """Optuna search over LightGBM hyperparameters using expanding-window CV."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial: optuna.Trial) -> float:
        params = {
            **_base_params(),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 20, 300),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.6, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),
            "bagging_freq": trial.suggest_int("bagging_freq", 0, 7),
            "lambda_l1": trial.suggest_float("lambda_l1", 1e-4, 1.0, log=True),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-4, 1.0, log=True),
        }
        return _cv_mae(
            train_df,
            params,
            n_folds=CONFIG.optuna.cv_n_folds,
            num_boost_round=CONFIG.lgbm.n_estimators,
        )

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=CONFIG.seed),
    )
    study.optimize(
        objective, n_trials=CONFIG.optuna.n_trials, timeout=CONFIG.optuna.timeout,
        show_progress_bar=False,
    )
    logger.info(
        "LightGBM tuning done. Best CV MAE=%.6f params=%s",
        study.best_value, study.best_params,
    )
    return dict(study.best_params)


def fit_lgbm(
    train_df: pd.DataFrame, val_df: pd.DataFrame, params: dict[str, Any] | None = None
) -> FittedLgbm:
    """Train LightGBM on train_df with early stopping on val_df.

    If `params` is None, run Optuna tuning on train_df first.
    """
    best_params = params if params is not None else tune_lgbm(train_df)
    full_params = {**_base_params(), **best_params}

    dtrain = lgb.Dataset(
        _to_lgb_frame(train_df[FEATURE_COLUMNS]),
        label=train_df["target"].to_numpy(),
        categorical_feature=CATEGORICAL_FEATURES,
        free_raw_data=False,
    )
    dval = lgb.Dataset(
        _to_lgb_frame(val_df[FEATURE_COLUMNS]),
        label=val_df["target"].to_numpy(),
        categorical_feature=CATEGORICAL_FEATURES,
        reference=dtrain,
        free_raw_data=False,
    )
    booster = lgb.train(
        full_params,
        dtrain,
        num_boost_round=CONFIG.lgbm.n_estimators,
        valid_sets=[dval],
        callbacks=[
            lgb.early_stopping(CONFIG.lgbm.early_stopping_rounds, verbose=False),
            lgb.log_evaluation(0),
        ],
    )
    logger.info("LightGBM final best_iteration=%d", booster.best_iteration)
    return FittedLgbm(model=booster, best_params=best_params)
