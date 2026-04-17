"""Report plots: actual vs predicted, residuals, feature importance, scatter."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.features.engineering import FEATURE_COLUMNS


def plot_actual_vs_predicted_for_ticker(
    df: pd.DataFrame, secid: str, model_col: str, out_path: Path
) -> None:
    sub = df[df["secid"].astype(str) == secid].sort_values("trade_date")
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(sub["trade_date"], sub["target"], label="Actual |log_return(t+1)|", lw=1.0)
    ax.plot(
        sub["trade_date"], sub[model_col],
        label=f"Predicted ({model_col})", lw=1.0, alpha=0.85,
    )
    ax.set_title(f"Realized volatility: actual vs predicted ({secid}, test period)")
    ax.set_xlabel("Date")
    ax.set_ylabel("|log_return|")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_residuals_over_time(df: pd.DataFrame, model_col: str, out_path: Path) -> None:
    residuals = df["target"] - df[model_col]
    mean_resid = (
        df[["trade_date"]].assign(residual=residuals).groupby("trade_date")["residual"].mean()
    )
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(mean_resid.index, mean_resid.values, lw=1.0)
    ax.axhline(0.0, color="red", lw=0.8)
    ax.set_title(f"Residuals over time ({model_col}, mean across all tickers)")
    ax.set_xlabel("Date")
    ax.set_ylabel("actual − predicted")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_feature_importance_lgbm(booster: object, out_path: Path, top_n: int = 15) -> None:
    get_importance = getattr(booster, "feature_importance", None)
    if get_importance is None:
        return
    gains = np.asarray(get_importance(importance_type="gain"))
    names = np.asarray(FEATURE_COLUMNS)
    order = np.argsort(gains)[::-1][:top_n]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(np.arange(len(order)), gains[order][::-1])
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels(names[order][::-1])
    ax.set_title(f"LightGBM feature importance (gain) — top {top_n}")
    ax.set_xlabel("Gain")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_scatter_actual_vs_predicted(
    df: pd.DataFrame, model_col: str, out_path: Path, sample: int = 20000
) -> None:
    sub = df.sample(min(sample, len(df)), random_state=42) if len(df) > sample else df
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(sub["target"], sub[model_col], s=3, alpha=0.3)
    lo = float(min(sub["target"].min(), sub[model_col].min()))
    hi = float(max(sub["target"].max(), sub[model_col].max()))
    ax.plot([lo, hi], [lo, hi], "r--", lw=1.0, label="y=x")
    ax.set_xlabel("Actual |log_return(t+1)|")
    ax.set_ylabel("Predicted")
    ax.set_title(f"Scatter: actual vs predicted ({model_col}, test)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
