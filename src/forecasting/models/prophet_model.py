"""Prophet - a classic statistical model from Meta.

Prophet fits ONE model per time series: trend + yearly seasonality +
holiday effects. It is easy to explain, but slow for thousands of series,
so we run it on a random sample of series (config: prophet_sample_series).
"""
from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd

logging.getLogger("prophet").setLevel(logging.ERROR)
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", category=FutureWarning)


def _fit_one(series: pd.DataFrame, future: pd.DataFrame) -> np.ndarray:
    from prophet import Prophet

    train = series.rename(columns={"week_start": "ds", "sales": "y"})[["ds", "y", "event_days"]]
    if len(train) < 10 or train["y"].sum() == 0:
        return np.full(len(future), train["y"].tail(4).mean() if len(train) else 0.0)

    m = Prophet(
        yearly_seasonality=len(train) >= 104,  # needs ~2 years to learn a yearly pattern
        weekly_seasonality=False,              # weekly data has no day-of-week pattern
        daily_seasonality=False,
        seasonality_mode="additive",
        changepoint_prior_scale=0.05,
        uncertainty_samples=0,                 # skip interval sampling -> much faster
    )
    m.add_regressor("event_days")
    m.fit(train)
    fut = future.rename(columns={"week_start": "ds"})[["ds", "event_days"]]
    return np.clip(m.predict(fut)["yhat"].to_numpy(), 0, None)


def predict_prophet(hist: pd.DataFrame, test: pd.DataFrame, cutoff: int, ids) -> pd.DataFrame:
    hist = hist[(hist["week_idx"] <= cutoff) & hist["id"].isin(ids)]
    test = test[test["id"].isin(ids)]
    parts = []
    for sid, fut in test.groupby("id"):
        series = hist[hist["id"] == sid].sort_values("week_start")
        pred = _fit_one(series, fut.sort_values("week_start"))
        parts.append(pd.DataFrame({
            "id": sid,
            "week_idx": fut.sort_values("week_start")["week_idx"].to_numpy(),
            "prophet": pred,
        }))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["id", "week_idx", "prophet"])
