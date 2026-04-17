"""Tests for metrics: MAE/RMSE math, QLIKE asymmetry, improvement calculation."""

from __future__ import annotations

import numpy as np

from src.evaluation.metrics import improvement_pct, mae, qlike, r2, rmse


def test_mae_rmse_basic() -> None:
    y = np.array([1.0, 2.0, 3.0])
    p = np.array([1.5, 2.0, 2.0])
    assert mae(y, p) == (0.5 + 0.0 + 1.0) / 3
    assert rmse(y, p) == np.sqrt((0.25 + 0 + 1.0) / 3)


def test_r2_perfect_and_flat() -> None:
    y = np.array([1.0, 2.0, 3.0])
    assert abs(r2(y, y) - 1.0) < 1e-12
    flat = np.full_like(y, y.mean())
    assert abs(r2(y, flat)) < 1e-12


def test_qlike_penalizes_underprediction_more() -> None:
    """Asymmetry: predicting half the true vol hurts more than predicting double."""
    y = np.array([0.02, 0.03, 0.025])
    under = y * 0.5
    over = y * 2.0
    assert qlike(y, under) > qlike(y, over)


def test_improvement_pct() -> None:
    assert abs(improvement_pct(metric=0.9, baseline=1.0) - 10.0) < 1e-12
    assert abs(improvement_pct(metric=1.1, baseline=1.0) + 10.0) < 1e-12
