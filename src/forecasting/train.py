"""STEP 3 - Backtest every model, then train the final model and forecast.

Outputs (data/outputs):
  metrics_all_series.csv     baselines vs LightGBM on every series
  metrics_sample.csv         all 5 models (incl. Prophet) on the same sample
  backtest.parquet           actual vs predicted, per fold, per model
  forecast.parquet           next 4 weeks: P10 / P50 / P90 per item-store
  history.parquet            recent actual sales (for the dashboard)
  feature_importance.csv     which features the model uses most
  drivers.parquet            top reasons behind each future forecast
  lgbm_*.txt                 the saved models
  run_info.json              dates, sizes, interval coverage
"""
from __future__ import annotations

import json
import logging
import time

import numpy as np
import pandas as pd

from .features import CATEGORICAL, feature_columns
from .metrics import comparison_table
from .models import lgbm_model
from .models.baselines import predict_baselines
from .models.prophet_model import predict_prophet
from .validation import make_folds

log = logging.getLogger(__name__)
BASELINES = ["naive_last_week", "moving_avg_4w", "seasonal_naive"]


def load_features(cfg) -> pd.DataFrame:
    df = pd.read_parquet(cfg.data.processed_dir / "features.parquet")
    df["week_start"] = pd.to_datetime(df["week_start"])
    for c in CATEGORICAL:
        df[c] = df[c].astype("category")
    num = df.select_dtypes(include=["float64", "int64"]).columns.difference(["sales", "week_idx"])
    df[num] = df[num].astype("float32")  # halves the memory
    return df.sort_values(["id", "week_idx"]).reset_index(drop=True)


def _mlflow(cfg):
    if not cfg.mlflow.enabled:
        return None
    try:
        import mlflow
        mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
        mlflow.set_experiment(cfg.mlflow.experiment)
        return mlflow
    except Exception as e:  # MLflow is optional
        log.warning("MLflow disabled: %s", e)
        return None


def _scale(df: pd.DataFrame) -> np.ndarray:
    """Typical size of an item's sales, so big and small sellers are treated fairly."""
    return df["roll_mean_13"].fillna(0).to_numpy() + 1.0


def conformal_qhat(lo, hi, y, scale, target: float = 0.8) -> float:
    """How much (in 'scale' units) we must widen [lo, hi] so `target` share of actuals fall inside."""
    score = np.maximum(lo - y, y - hi) / scale
    n = len(score)
    level = min(1.0, np.ceil((n + 1) * target) / n)
    return float(np.quantile(score, level))


def widen(lo, hi, scale, qhat):
    return np.clip(lo - qhat * scale, 0, None), hi + qhat * scale


def backtest(df: pd.DataFrame, cfg, features: list[str], sample_ids) -> tuple[pd.DataFrame, int, dict]:
    hist = df[~df["is_future"]]
    h = cfg.forecast.horizon_weeks
    folds = make_folds(int(hist["week_idx"].max()), cfg.validation.n_folds, h, cfg.validation.step_weeks)
    hist_small = hist[["id", "week_idx", "week_start", "sales", "event_days"]]

    all_preds, best_iters, coverage = [], [], {}
    for fold in folds:
        t = time.time()
        train = hist[(hist["week_idx"] <= fold.cutoff) & hist[f"lag_{cfg.forecast.min_lag}"].notna()]
        test = hist[(hist["week_idx"] >= fold.test_start) & (hist["week_idx"] <= fold.test_end)]

        preds = test[["id", "item_id", "store_id", "dept_id", "week_idx", "week_start", "sales"]].copy()
        preds["fold"] = fold.number
        preds["horizon"] = preds["week_idx"] - fold.cutoff

        b = predict_baselines(hist_small, test, fold.cutoff)
        preds = preds.merge(b, on=["id", "week_idx"], how="left")

        model, best = lgbm_model.fit_with_early_stopping(train, features, cfg, h)
        best_iters.append(best)
        preds["lightgbm"] = lgbm_model.predict(model, test, features)

        if fold.number >= len(folds) - 1:
            # Forecast RANGE (P10..P90) for the two most recent folds.
            # Raw quantile models are often too narrow, so we calibrate them with
            # "conformal prediction": measure on fold N-1 how far actuals fall
            # outside the range, then widen the range by that amount on fold N.
            qm = lgbm_model.fit_quantiles(train, features, cfg, best)
            lo, hi = lgbm_model.predict(qm[0.1], test, features), lgbm_model.predict(qm[0.9], test, features)
            lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
            scale = _scale(test)
            y = test["sales"].to_numpy()
            if fold.number == len(folds) - 1:
                q_prev = conformal_qhat(lo, hi, y, scale)
            else:
                lo_c, hi_c = widen(lo, hi, scale, q_prev)
                coverage = {
                    "p10_p90_coverage_raw_%": float(np.mean((y >= lo) & (y <= hi)) * 100),
                    "p10_p90_coverage_calibrated_%": float(np.mean((y >= lo_c) & (y <= hi_c)) * 100),
                }
                coverage["conformal_qhat"] = conformal_qhat(lo, hi, y, scale)

        p = predict_prophet(hist_small, test, fold.cutoff, sample_ids)
        preds = preds.merge(p, on=["id", "week_idx"], how="left")

        all_preds.append(preds)
        log.info("Fold %d (cutoff week %d): trees=%d, %.0fs", fold.number, fold.cutoff, best, time.time() - t)

    return pd.concat(all_preds, ignore_index=True), int(np.mean(best_iters)), coverage


def final_forecast(df: pd.DataFrame, cfg, features, n_rounds: int, qhat: float = 0.0):
    hist = df[~df["is_future"] & df[f"lag_{cfg.forecast.min_lag}"].notna()]
    fut = df[df["is_future"]].copy()

    model = lgbm_model.fit_fixed(hist, features, cfg, n_rounds)
    q = lgbm_model.fit_quantiles(hist, features, cfg, n_rounds)

    p50 = lgbm_model.predict(model, fut, features)
    p10 = lgbm_model.predict(q[0.1], fut, features)
    p90 = lgbm_model.predict(q[0.9], fut, features)
    p10, p90 = np.minimum(p10, p90), np.maximum(p10, p90)
    p10, p90 = widen(p10, p90, _scale(fut), qhat)  # conformal calibration from the backtest
    stacked = np.sort(np.vstack([p10, p50, p90]), axis=0)  # guarantee P10 <= P50 <= P90

    last_week = hist["week_idx"].max()
    out = fut[["id", "item_id", "dept_id", "store_id", "state_id", "week_start",
               "event_days", "event_names", "sell_price"]].copy()
    out["horizon"] = fut["week_idx"].to_numpy() - last_week
    out["p10"], out["p50"], out["p90"] = stacked[0], stacked[1], stacked[2]
    for c in ("item_id", "dept_id", "store_id", "state_id"):
        out[c] = out[c].astype(str)

    # Explain each forecast: LightGBM can split a prediction into one
    # contribution per feature (same idea as SHAP values, built in).
    contrib = model.predict(fut[features], pred_contrib=True)[:, :-1]
    top = np.argsort(-np.abs(contrib), axis=1)[:, :5]
    rows = []
    for i, (sid, ws) in enumerate(zip(fut["id"].to_numpy(), fut["week_start"].to_numpy(), strict=True)):
        for rank, j in enumerate(top[i]):
            rows.append((sid, ws, rank + 1, features[j], float(contrib[i, j])))
    drivers = pd.DataFrame(rows, columns=["id", "week_start", "rank", "feature", "contribution"])

    imp = pd.DataFrame({
        "feature": features,
        "gain": model.feature_importance("gain"),
        "splits": model.feature_importance("split"),
    }).sort_values("gain", ascending=False)
    imp["gain_share_%"] = imp["gain"] / imp["gain"].sum() * 100
    return model, q, out, drivers, imp


def _clean(name: str) -> str:
    return name.replace("%", "pct")


def _log_to_mlflow(mlflow, cfg, n_rounds, table, coverage, out) -> None:
    """Record parameters, metrics and files so every experiment can be compared later."""
    try:
        mlflow.log_params(dict(vars(cfg.lightgbm)))
        mlflow.log_params({"n_trees": n_rounds, "horizon": cfg.forecast.horizon_weeks,
                           "categories": str(cfg.data.categories)})
        for m, r in table.iterrows():
            mlflow.log_metrics({f"{m}_WAPE": r["WAPE_%"], f"{m}_MAE": r["MAE"],
                                f"{m}_RMSE": r["RMSE"], f"{m}_MAPE": r["MAPE_%"]})
        mlflow.log_metrics({_clean(k): v for k, v in coverage.items()})
        for f in ("metrics_all_series.csv", "metrics_sample.csv", "feature_importance.csv", "lgbm_p50.txt"):
            mlflow.log_artifact(str(out / f))
    except Exception as e:  # tracking must never break training
        log.warning("MLflow logging failed: %s", e)


def run_train(cfg) -> None:
    t0 = time.time()
    out = cfg.data.output_dir
    out.mkdir(parents=True, exist_ok=True)

    df = load_features(cfg)
    features = feature_columns(cfg)
    ids = df["id"].unique()
    rng = np.random.default_rng(cfg.evaluation.random_seed)
    sample_ids = set(rng.choice(ids, size=min(cfg.evaluation.prophet_sample_series, len(ids)), replace=False))
    log.info("Loaded %s rows, %s series, %d features", f"{len(df):,}", f"{len(ids):,}", len(features))

    mlflow = _mlflow(cfg)
    run = mlflow.start_run(run_name="lightgbm-global") if mlflow else None
    try:
        preds, n_rounds, coverage = backtest(df, cfg, features, sample_ids)
        models_all = BASELINES + ["lightgbm"]
        table_all = comparison_table(preds, models_all, "seasonal_naive")
        sample = preds[preds["id"].isin(sample_ids)]
        table_sample = comparison_table(sample, models_all + ["prophet"], "seasonal_naive")
        table_all.to_csv(out / "metrics_all_series.csv")
        table_sample.to_csv(out / "metrics_sample.csv")
        by_h = preds.groupby("horizon").apply(
            lambda g: pd.Series({m: np.sum(np.abs(g["sales"] - g[m])) / g["sales"].sum() * 100 for m in models_all}),
            include_groups=False,
        )
        by_h.to_csv(out / "wape_by_horizon.csv")
        for c in ("item_id", "store_id", "dept_id"):
            preds[c] = preds[c].astype(str)
        preds.to_parquet(out / "backtest.parquet", index=False)
        log.info("\n%s", table_all.round(2).to_string())

        model, q, fc, drivers, imp = final_forecast(df, cfg, features, n_rounds, coverage.get("conformal_qhat", 0.0))
        fc.to_parquet(out / "forecast.parquet", index=False)
        drivers.to_parquet(out / "drivers.parquet", index=False)
        imp.to_csv(out / "feature_importance.csv", index=False)
        model.save_model(str(out / "lgbm_p50.txt"))
        q[0.1].save_model(str(out / "lgbm_p10.txt"))
        q[0.9].save_model(str(out / "lgbm_p90.txt"))

        hist = df[~df["is_future"]]
        recent = hist[hist["week_idx"] > hist["week_idx"].max() - cfg.dashboard.history_weeks]
        recent = recent[["id", "item_id", "dept_id", "store_id", "state_id", "week_start",
                         "sales", "sell_price", "event_names"]].copy()
        for c in ("item_id", "dept_id", "store_id", "state_id"):
            recent[c] = recent[c].astype(str)
        recent.to_parquet(out / "history.parquet", index=False)

        lgb_row = table_all.loc["lightgbm"]
        info = {
            "n_series": len(ids),
            "n_weekly_rows": int((~df["is_future"]).sum()),
            "first_week": str(hist["week_start"].min().date()),
            "last_week": str(hist["week_start"].max().date()),
            "horizon_weeks": cfg.forecast.horizon_weeks,
            "n_folds": cfg.validation.n_folds,
            "n_trees": n_rounds,
            "prophet_sample_series": len(sample_ids),
            "categories": cfg.data.categories or "all",
            **coverage,
            "lightgbm_WAPE_%": float(lgb_row["WAPE_%"]),
            "lightgbm_MAPE_%": float(lgb_row["MAPE_%"]),
            "WAPE_improvement_vs_seasonal_naive_%": float(lgb_row["WAPE_%_vs_seasonal_naive"]),
            "MAPE_improvement_vs_seasonal_naive_%": float(lgb_row["MAPE_%_vs_seasonal_naive"]),
            "runtime_seconds": round(time.time() - t0, 1),
        }
        (out / "run_info.json").write_text(json.dumps(info, indent=2))

        if mlflow:
            _log_to_mlflow(mlflow, cfg, n_rounds, table_all, coverage, out)
        log.info("Training done in %.0fs", time.time() - t0)
    finally:
        if run:
            mlflow.end_run()
