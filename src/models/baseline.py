"""Historical-volatility baseline: predict t+1 volatility as rv_21(t)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def predict_rv21(df: pd.DataFrame) -> np.ndarray:
    """Baseline forecast: y_hat(t+1) = rv_21(t).

    Assumes `rv_21` column exists (built in features.engineering) and target row aligns
    with end-of-day t features.
    """
    return df["rv_21"].to_numpy(dtype=float)
