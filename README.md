# 📦 Retail Demand Forecasting (M5 · PySpark · LightGBM · Streamlit)

Forecast weekly product sales for the next **4 weeks** for every item in every store,
and turn the forecast into an **order plan** and **plain-English business advice**.

Built on the **M5 Forecasting** dataset (Walmart, ~30,000 item-store series, ~59M daily rows).

```
  M5 CSV files (Kaggle)
   sales_train_evaluation.csv  calendar.csv  sell_prices.csv
            |
            v
  [ PySpark prep ]  unpivot days -> rows, join calendar + prices,
                    daily -> weekly, drop pre-launch weeks
            |
            v   data/processed/weekly_sales.parquet
  [ PySpark features ]  lags 4..52, rolling mean/std/max, holidays,
                        SNAP days, price features, + 4 future weeks
            |
            v   data/processed/features.parquet
  [ Backtest ]  3 time-based folds x 4 weeks
                naive | moving avg | seasonal naive | Prophet | LightGBM
            |
            v   metrics tables, coverage of P10..P90
  [ Final model ]  LightGBM P50 + P10/P90 (conformal-calibrated)
            |
            v   data/outputs/*.parquet  (+ MLflow run)
  [ Streamlit + DuckDB ]  pick product -> 4-week forecast,
                          order plan, drivers, advice (rules + local LLM)
```

| Layer | Tools |
|---|---|
| Big-data prep | **PySpark** (unpivot, joins, window functions) on Colab / Databricks |
| Models | Naive, Moving average, Seasonal naive, **Prophet**, global **LightGBM** (Tweedie) |
| Uncertainty | LightGBM quantile models (P10/P90) + **conformal calibration** |
| Validation | Rolling-origin **time-based backtest** (3 cut-offs × 4 weeks) |
| Tracking | **MLflow** (local SQLite, no account) |
| App | **Streamlit** + **DuckDB** + Plotly |
| AI summary | Optional **local LLM via Ollama** – free, no API key |
| Quality | pytest (incl. a data-leakage test), Ruff, GitHub Actions, Docker |

## Quick start

```bash
pip install -r requirements.txt && pip install -e .     # Java 17+ needed for Spark

python scripts/make_sample_data.py          # fake data in M5 format (2-min test)
# or: bash scripts/download_m5.sh           # real M5 data (free Kaggle token)

python -m forecasting.pipeline --stage all  # Spark prep -> features -> backtest -> forecast
streamlit run app/streamlit_app.py          # open http://localhost:8501
```

On Google Colab: open `notebooks/run_on_colab.ipynb`.

## Results

Fill this table from `data/outputs/metrics_sample.csv` after running on the **real** M5 data.

| Model | MAE | RMSE | MAPE % | WAPE % |
|---|---|---|---|---|
| Naive (last week) | | | | |
| Seasonal naive | | | | |
| Moving average 4w | | | | |
| Prophet | | | | |
| **LightGBM** | | | | |

## Project structure

```
configs/config.yaml        all settings
src/forecasting/
  prep.py                  PySpark: wide -> long, daily -> weekly, prices, launch weeks
  features.py              PySpark window functions: lags, rolling stats, calendar, price
  validation.py            rolling-origin folds
  models/                  baselines, Prophet, LightGBM
  metrics.py               MAE, RMSE, MAPE, WAPE, Bias
  train.py                 backtest, final model, forecast, explanations, MLflow
  advice.py / llm.py       business advice (rules + optional local LLM)
  pipeline.py              CLI entry point
app/streamlit_app.py       dashboard
tests/                     unit tests + leakage test
docs/GUIDE.md              full step-by-step explanation
```

Full explanation of every step: **[docs/GUIDE.md](docs/GUIDE.md)**.
