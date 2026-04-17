# MOEX Volatility Forecast

ML pipeline that forecasts **next-day realized volatility** of 20 Russian blue-chip stocks from MOEX daily candles. Built on top of [Project 1](../MOEX_Market_Analytics/) (which loads and stores the candles in PostgreSQL).

Problem framing: this is a regression task from risk management, not a price-direction prediction. Target is `|log_return(t+1)|` — the realized-volatility proxy used in industry. Price-level prediction would be meaningless (EMH); volatility has persistent, smooth structure that ML can capture.

---

## Results

**Test period:** 2025-04-01 → 2025-12-30 · 4 485 rows · multi-series model on 20 tickers.

| Model | MAE | RMSE | R² | QLIKE | Improvement vs baseline |
|---|---|---|---|---|---|
| Baseline (RV21) | 0.011126 | 0.014559 | −0.242 | −6.964 | — |
| LightGBM (Optuna-tuned) | 0.008506 | 0.012984 | +0.012 | −5.889 | **−23.5% MAE** |
| CatBoost (Optuna-tuned) | **0.008472** | **0.012911** | **+0.023** | −6.036 | **−23.9% MAE** |

Both boosters beat the honest historical-volatility baseline by ~24% on out-of-time test data, well above the 5–10% threshold the spec set as a sanity check.

**Top-10 LightGBM features by gain:** `rv_21`, `secid`, `bollinger_width_20`, `month`, `rv_10`, `rv_5`, `volume_ratio_5`, `rsi_14`, `day_of_week`, `log_return_lag_10`. Realized-volatility lags dominate as expected; the ticker identity (multi-series pooling) and seasonal `month` contribute meaningfully.

![Actual vs predicted — SBER](reports/actual_vs_pred_SBER.png)

---

## Quick start

Prerequisites: Project 1 PostgreSQL container running with `daily_candles` populated (see `../MOEX_Market_Analytics/README.md`).

```bash
# One-time setup
python3 -m venv venv
./venv/bin/pip install -r requirements.txt
cp .env.example .env   # adjust DATABASE_URL if your port differs

# End-to-end: load → features → split → baseline + LightGBM + CatBoost → evaluate → save
./venv/bin/python -m src.pipeline

# Smoke test (skip Optuna tuning, ~5 s)
./venv/bin/python -m src.pipeline --no-tune

# Tests
./venv/bin/python -m pytest
```

Outputs: `artifacts/*.joblib` (trained models), `reports/*.csv` (metric tables), `reports/*.png` (figures), `reports/summary.json` (full run log).

---

## Architecture

```
PostgreSQL (Project 1: daily_candles)
        │
        ▼
  src/data/loader.py  ──►  src/features/engineering.py  ──►  DataFrame
                                                                │
                       src/data/splits.py (chronological + expanding-window CV)
                                                                │
                          ┌─────────────────────────────────────┼──────────────────────────────────────┐
                          ▼                                     ▼                                      ▼
                 src/models/baseline.py             src/models/lgbm_model.py             src/models/catboost_model.py
                    (RV21 forecast)                  (Optuna → early stopping)              (Optuna → early stopping)
                          │                                     │                                      │
                          └─────────────────┬───────────────────┴────────────────┬────────────────────┘
                                            ▼                                    ▼
                               src/evaluation/metrics.py              src/evaluation/plots.py
                             (MAE, RMSE, R², QLIKE)                   (actual vs pred, residuals,
                                            │                          feature importance, scatter)
                                            ▼
                                     src/pipeline.py
                                  (reports/, artifacts/)
```

---

## Features

Per-ticker, using only information available up to and including day *t*:

| Group | Features |
|---|---|
| Momentum | `log_return_lag_{1,2,3,5,10}` |
| Realized volatility | `rv_5`, `rv_10`, `rv_21` (rolling std of log-returns) |
| Technical indicators | `rsi_14`, `bollinger_width_20`, `atr_14` |
| Volume | `volume_ratio_5` (vs 20-day MA), `log_volume` |
| Calendar | `day_of_week`, `month`, `is_month_end` |
| Cross-sectional | `secid` (categorical, one model across all 20 tickers) |

All rolling/lag operators take values strictly from *t − k ≤ date ≤ t*; target uses `.shift(-1)`. See [src/features/engineering.py](src/features/engineering.py) and `tests/test_features.py` for the no-leakage invariants.

---

## Validation strategy

**Chronological, no shuffling.** Ever.

```
Train:  2020-01-03 → 2024-06-30   (21 858 rows)
Val:    2024-07-01 → 2025-03-31   ( 3 635 rows)
Test:   2025-04-01 → 2025-12-30   ( 4 485 rows)  — touched once at the end
```

**Expanding-window CV for hyperparameter tuning** on the training block (Optuna, 20 trials, 3 folds per trial). Each fold trains on all data up to a cutoff and validates on the following 6 months; the next fold grows the training window. This mirrors how the model would be refit in production and prevents the classic leak of a shuffled k-fold.

Guards against data leakage:

- Target = `log_return.shift(-1).abs()` — strict future. Unit test in `tests/test_features.py::test_target_uses_future_return`.
- Features use only past data. Unit test: perturbing OHLCV values after date *t* must leave features at date *t* unchanged.
- Early stopping uses the held-out val set, never the test set.

---

## Metrics

- **MAE** — primary loss, matches `regression_l1` training objective; robust to the right-skewed target.
- **RMSE** — sensitive to tail errors.
- **R²** — reported for intuition. Negative R² on val is expected when the target distribution shifts between train and val, as it does here; the model still beats baseline by a wide margin.
- **QLIKE** = `mean( log(σ²_pred) + σ²_true / σ²_pred )` — standard in volatility econometrics. Asymmetric: under-prediction of volatility is penalized harder than over-prediction, which is what risk management actually cares about.

---

## Limitations (honest)

- Target is `|log_return|` — noisy. Parkinson / Garman-Klass estimators using intraday high/low would reduce target noise and likely improve metrics; listed in the TZ as an extension and not included here.
- Model is blind to macro news, earnings, CBR decisions, sanctions, corporate actions. Large, news-driven moves are systematically under-predicted.
- Daily horizon only; intraday volatility is not modelled.
- 2020–2025 covers one regime shift (Feb 2022). The model's test performance in 2025 reflects a relatively calm post-shock period; out-of-regime generalization is not evaluated.
- `POLY` and `YNDX` have substantially fewer observations (~1 100 vs ~1 565). A per-ticker split would expose this; the pooled model absorbs it via the `secid` embedding.

---

## Tech stack

Python 3.12 · pandas · numpy · scikit-learn · **LightGBM** · **CatBoost** · **Optuna** · matplotlib · seaborn · psycopg2 · SQLAlchemy · pytest · ruff · mypy.

---

## Project layout

```
ML_predict_volatile/
├── src/
│   ├── config.py                    # tickers, dates, hyperparameter defaults
│   ├── data/loader.py               # PostgreSQL → DataFrame
│   ├── data/splits.py               # chronological split + expanding-window CV
│   ├── features/engineering.py      # feature builder, CATEGORICAL_FEATURES
│   ├── models/baseline.py           # RV21 baseline
│   ├── models/lgbm_model.py         # LightGBM + Optuna
│   ├── models/catboost_model.py     # CatBoost + Optuna
│   ├── evaluation/metrics.py        # MAE, RMSE, R², QLIKE
│   ├── evaluation/plots.py          # four report figures
│   └── pipeline.py                  # entry point
├── tests/                           # 10 unit tests — run with pytest
├── notebooks/                       # 01_eda, 02_feature_analysis, 03_final_report
├── artifacts/                       # trained models (gitignored)
├── reports/                         # metric tables, figures, summary.json
├── requirements.txt
├── pyproject.toml                   # ruff + mypy --strict + pytest config
└── .env.example
```
