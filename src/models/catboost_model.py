"""CatBoost volatility model with Optuna hyperparameter search (time-series CV)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostRegressor, Pool

from src.config import CONFIG
from src.data.splits import expanding_window_folds
from src.evaluation.metrics import mae
from src.features.engineering import CATEGORICAL_FEATURES, FEATURE_COLUMNS

logger = logging.getLogger(__name__)


def _to_cat_frame(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for col in CATEGORICAL_FEATURES:
        if col in X.columns:
            X[col] = X[col].astype(str)
    return X


def _make_pool(df: pd.DataFrame) -> Pool:
    return Pool(
        data=_to_cat_frame(df[FEATURE_COLUMNS]),
        label=df["target"].to_numpy(),
        cat_features=CATEGORICAL_FEATURES,
    )


@dataclass
class FittedCatboost:
    model: CatBoostRegressor
    best_params: dict[str, Any]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        pool = Pool(data=_to_cat_frame(X[FEATURE_COLUMNS]), cat_features=CATEGORICAL_FEATURES)
        return np.asarray(self.model.predict(pool), dtype=float)


def _base_params(seed: int = CONFIG.seed) -> dict[str, Any]:
    return {
        "loss_function": "MAE",
        "eval_metric": "MAE",
        "learning_rate": CONFIG.catboost.learning_rate,
        "iterations": CONFIG.catboost.iterations,
        "random_seed": seed,
        "verbose": False,
        "allow_writing_files": False,
    }


def _cv_mae(train_df: pd.DataFrame, params: dict[str, Any], n_folds: int) -> float:
    scores: list[float] = []
    for tr_idx, va_idx in expanding_window_folds(train_df, n_folds=n_folds):
        tr = train_df.loc[tr_idx]
        va = train_df.loc[va_idx]
        model = CatBoostRegressor(
            **params, early_stopping_rounds=CONFIG.catboost.early_stopping_rounds
        )
        model.fit(_make_pool(tr), eval_set=_make_pool(va), verbose=False)
        preds = model.predict(
            Pool(data=_to_cat_frame(va[FEATURE_COLUMNS]), cat_features=CATEGORICAL_FEATURES)
        )
        scores.append(mae(va["target"].to_numpy(), np.asarray(preds, dtype=float)))
    return float(np.mean(scores))


def tune_catboost(train_df: pd.DataFrame) -> dict[str, Any]:
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial: optuna.Trial) -> float:
        params = {
            **_base_params(),
            "depth": trial.suggest_int("depth", 4, 10),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0, log=True),
            "random_strength": trial.suggest_float("random_strength", 1e-3, 10.0, log=True),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
            "border_count": trial.suggest_int("border_count", 32, 255),
        }
        return _cv_mae(train_df, params, n_folds=CONFIG.optuna.cv_n_folds)

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=CONFIG.seed),
    )
    study.optimize(
        objective, n_trials=CONFIG.optuna.n_trials, timeout=CONFIG.optuna.timeout,
        show_progress_bar=False,
    )
    logger.info(
        "CatBoost tuning done. Best CV MAE=%.6f params=%s",
        study.best_value, study.best_params,
    )
    return dict(study.best_params)


def fit_catboost(
    train_df: pd.DataFrame, val_df: pd.DataFrame, params: dict[str, Any] | None = None
) -> FittedCatboost:
    best_params = params if params is not None else tune_catboost(train_df)
    full_params = {**_base_params(), **best_params}
    model = CatBoostRegressor(
        **full_params, early_stopping_rounds=CONFIG.catboost.early_stopping_rounds
    )
    model.fit(_make_pool(train_df), eval_set=_make_pool(val_df), verbose=False)
    logger.info("CatBoost final tree_count=%d", model.tree_count_)
    return FittedCatboost(model=model, best_params=best_params)
