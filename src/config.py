"""Centralized configuration: paths, splits, hyperparameters, ticker list."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"

RANDOM_SEED = 42

TICKERS: list[str] = [
    "SBER", "GAZP", "LKOH", "GMKN", "NVTK", "ROSN", "TATN", "SNGS", "SNGSP",
    "YNDX", "MGNT", "VTBR", "ALRS", "CHMF", "NLMK", "PLZL", "POLY", "MTSS",
    "PHOR", "IRAO",
]

DATA_START = date(2020, 1, 1)

TRAIN_END = date(2024, 6, 30)
VAL_END = date(2025, 3, 31)
# Test: VAL_END + 1 day → last available date in DB


@dataclass(frozen=True)
class LgbmParams:
    n_estimators: int = 1000
    learning_rate: float = 0.05
    early_stopping_rounds: int = 50
    objective: str = "regression_l1"
    metric: str = "mae"
    random_state: int = RANDOM_SEED


@dataclass(frozen=True)
class CatboostParams:
    iterations: int = 1000
    learning_rate: float = 0.05
    early_stopping_rounds: int = 50
    loss_function: str = "MAE"
    random_state: int = RANDOM_SEED


@dataclass(frozen=True)
class OptunaParams:
    n_trials: int = 20
    timeout: int | None = None
    cv_n_folds: int = 3


def get_database_url() -> str:
    url = os.getenv("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL is not set. Check your .env file.")
    return url


@dataclass(frozen=True)
class Config:
    tickers: tuple[str, ...] = field(default_factory=lambda: tuple(TICKERS))
    data_start: date = DATA_START
    train_end: date = TRAIN_END
    val_end: date = VAL_END
    seed: int = RANDOM_SEED
    lgbm: LgbmParams = field(default_factory=LgbmParams)
    catboost: CatboostParams = field(default_factory=CatboostParams)
    optuna: OptunaParams = field(default_factory=OptunaParams)


CONFIG = Config()
