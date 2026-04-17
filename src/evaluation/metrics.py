"""Regression metrics for volatility forecasting: MAE, RMSE, R², QLIKE."""

from __future__ import annotations

import numpy as np
import pandas as pd

_EPS = 1e-8


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    if ss_tot == 0.0:
        return float("nan")
    return 1.0 - ss_res / ss_tot


def qlike(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Quasi-Likelihood loss on variances.

    QLIKE(sigma2_true, sigma2_pred) = mean( log(sigma2_pred) + sigma2_true / sigma2_pred ).
    Inputs are volatility proxies (|log_return|); we square them to get variances.
    Asymmetric: penalizes under-prediction more than over-prediction.
    Lower is better.
    """
    var_true = np.square(y_true) + _EPS
    var_pred = np.square(y_pred) + _EPS
    return float(np.mean(np.log(var_pred) + var_true / var_pred))


def compute_all(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "MAE": mae(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "R2": r2(y_true, y_pred),
        "QLIKE": qlike(y_true, y_pred),
    }


def improvement_pct(metric: float, baseline: float) -> float:
    """Relative improvement (%) vs baseline for a lower-is-better metric."""
    if baseline == 0.0:
        return float("nan")
    return 100.0 * (baseline - metric) / baseline


def summary_table(results: dict[str, dict[str, float]], baseline_name: str) -> pd.DataFrame:
    """Build comparison table; `Improvement` = % MAE reduction vs baseline."""
    baseline_mae = results[baseline_name]["MAE"]
    rows = []
    for name, m in results.items():
        rows.append(
            {
                "Model": name,
                "MAE": m["MAE"],
                "RMSE": m["RMSE"],
                "R2": m["R2"],
                "QLIKE": m["QLIKE"],
                "MAE_improvement_vs_baseline_%": improvement_pct(m["MAE"], baseline_mae),
            }
        )
    return pd.DataFrame(rows).set_index("Model")
