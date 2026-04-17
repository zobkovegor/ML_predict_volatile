"""End-to-end pipeline: load → features → split → baseline + LGBM + CatBoost → evaluate → save.

Run: `python -m src.pipeline`  (from the project root, with venv activated).
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict

import joblib
import numpy as np

from src.config import ARTIFACTS_DIR, CONFIG, REPORTS_DIR
from src.data.loader import load_candles
from src.data.splits import chronological_split
from src.evaluation.metrics import compute_all, summary_table
from src.evaluation.plots import (
    plot_actual_vs_predicted_for_ticker,
    plot_feature_importance_lgbm,
    plot_residuals_over_time,
    plot_scatter_actual_vs_predicted,
)
from src.features.engineering import FEATURE_COLUMNS, build_features
from src.models.baseline import predict_rv21
from src.models.catboost_model import fit_catboost
from src.models.lgbm_model import fit_lgbm

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s"
)
log = logging.getLogger("pipeline")


def run(skip_tuning: bool = False, sample_ticker_for_plot: str = "SBER") -> None:
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    log.info("Loading candles from Project 1 DB ...")
    candles = load_candles()
    log.info("Candles: %d rows, %d tickers, %s → %s",
             len(candles), candles["secid"].nunique(),
             candles["trade_date"].min().date(), candles["trade_date"].max().date())

    log.info("Building features ...")
    feat = build_features(candles)
    log.info("Feature matrix: %d rows × %d features", len(feat), len(FEATURE_COLUMNS))

    log.info("Chronological split: train ≤ %s, val ≤ %s, test > val_end",
             CONFIG.train_end, CONFIG.val_end)
    split = chronological_split(feat)
    log.info("Sizes — train=%d val=%d test=%d", len(split.train), len(split.val), len(split.test))

    # --- Baseline ---
    log.info("Scoring baseline RV21 on val / test ...")
    base_val_pred = predict_rv21(split.val)
    base_test_pred = predict_rv21(split.test)
    base_val = compute_all(split.val["target"].to_numpy(), base_val_pred)
    base_test = compute_all(split.test["target"].to_numpy(), base_test_pred)
    log.info("Baseline val: %s", base_val)
    log.info("Baseline test: %s", base_test)

    # Optionally skip Optuna for fast debug runs.
    lgbm_params = {} if skip_tuning else None
    cat_params = {} if skip_tuning else None

    # --- LightGBM ---
    log.info("Training LightGBM%s ...", " (no tuning)" if skip_tuning else "")
    lgbm = fit_lgbm(split.train, split.val, params=lgbm_params)
    lgbm_val_pred = lgbm.predict(split.val)
    lgbm_test_pred = lgbm.predict(split.test)
    lgbm_val = compute_all(split.val["target"].to_numpy(), lgbm_val_pred)
    lgbm_test = compute_all(split.test["target"].to_numpy(), lgbm_test_pred)
    log.info("LightGBM val: %s", lgbm_val)
    log.info("LightGBM test: %s", lgbm_test)
    joblib.dump(lgbm, ARTIFACTS_DIR / "lgbm.joblib")

    # --- CatBoost ---
    log.info("Training CatBoost%s ...", " (no tuning)" if skip_tuning else "")
    cat = fit_catboost(split.train, split.val, params=cat_params)
    cat_val_pred = cat.predict(split.val)
    cat_test_pred = cat.predict(split.test)
    cat_val = compute_all(split.val["target"].to_numpy(), cat_val_pred)
    cat_test = compute_all(split.test["target"].to_numpy(), cat_test_pred)
    log.info("CatBoost val: %s", cat_val)
    log.info("CatBoost test: %s", cat_test)
    joblib.dump(cat, ARTIFACTS_DIR / "catboost.joblib")

    # --- Summary ---
    val_results = {"Baseline_RV21": base_val, "LightGBM": lgbm_val, "CatBoost": cat_val}
    test_results = {"Baseline_RV21": base_test, "LightGBM": lgbm_test, "CatBoost": cat_test}
    val_table = summary_table(val_results, "Baseline_RV21")
    test_table = summary_table(test_results, "Baseline_RV21")
    log.info("\nValidation:\n%s", val_table.to_string())
    log.info("\nTest:\n%s", test_table.to_string())
    val_table.to_csv(REPORTS_DIR / "val_metrics.csv")
    test_table.to_csv(REPORTS_DIR / "test_metrics.csv")

    # --- Plots (on test) ---
    test_plot_df = split.test.copy()
    test_plot_df["pred_baseline"] = base_test_pred
    test_plot_df["pred_lgbm"] = lgbm_test_pred
    test_plot_df["pred_catboost"] = cat_test_pred
    test_plot_df.to_csv(REPORTS_DIR / "test_predictions.csv", index=False)

    plot_actual_vs_predicted_for_ticker(
        test_plot_df, sample_ticker_for_plot, "pred_lgbm",
        REPORTS_DIR / f"actual_vs_pred_{sample_ticker_for_plot}.png",
    )
    plot_residuals_over_time(test_plot_df, "pred_lgbm", REPORTS_DIR / "residuals_over_time.png")
    plot_feature_importance_lgbm(lgbm.model, REPORTS_DIR / "lgbm_feature_importance.png")
    plot_scatter_actual_vs_predicted(
        test_plot_df, "pred_lgbm", REPORTS_DIR / "scatter_actual_vs_pred.png"
    )

    summary = {
        "config": {
            "tickers": list(CONFIG.tickers),
            "data_start": str(CONFIG.data_start),
            "train_end": str(CONFIG.train_end),
            "val_end": str(CONFIG.val_end),
            "test_end": str(candles["trade_date"].max().date()),
            "n_features": len(FEATURE_COLUMNS),
            "n_rows_total": int(len(feat)),
            "n_rows_train": int(len(split.train)),
            "n_rows_val": int(len(split.val)),
            "n_rows_test": int(len(split.test)),
            "lgbm": asdict(CONFIG.lgbm),
            "catboost": asdict(CONFIG.catboost),
            "optuna": asdict(CONFIG.optuna),
        },
        "val_metrics": val_results,
        "test_metrics": test_results,
        "lgbm_best_params": lgbm.best_params,
        "catboost_best_params": cat.best_params,
    }
    (REPORTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log.info("Pipeline done. Artifacts in %s, reports in %s", ARTIFACTS_DIR, REPORTS_DIR)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--no-tune", action="store_true",
        help="Skip Optuna tuning (use default params). Useful for quick smoke tests.",
    )
    parser.add_argument(
        "--plot-ticker", default="SBER", help="Ticker used in the actual-vs-predicted plot."
    )
    args = parser.parse_args()
    np.random.seed(CONFIG.seed)
    run(skip_tuning=args.no_tune, sample_ticker_for_plot=args.plot_ticker)


if __name__ == "__main__":
    main()
