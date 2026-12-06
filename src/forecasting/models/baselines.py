"""Simple baselines. A fancy model is only useful if it beats these.

naive_last_week   every future week = sales of the cut-off week ("same as last week")
moving_avg_4w     every future week = average of the last 4 weeks
seasonal_naive    future week = sales in the same week last year (52 weeks back)
"""
from __future__ import annotations

import pandas as pd


def predict_baselines(hist: pd.DataFrame, test: pd.DataFrame, cutoff: int) -> pd.DataFrame:
    """hist: rows with week_idx <= cutoff.  test: rows to predict (id, week_idx)."""
    hist = hist[hist["week_idx"] <= cutoff]
    out = test[["id", "week_idx"]].copy()

    last = hist.loc[hist["week_idx"] == cutoff].set_index("id")["sales"]
    ma4 = hist.loc[hist["week_idx"] > cutoff - 4].groupby("id")["sales"].mean()

    out["naive_last_week"] = out["id"].map(last)
    out["moving_avg_4w"] = out["id"].map(ma4)

    lookup = hist.set_index(["id", "week_idx"])["sales"]
    keys = pd.MultiIndex.from_arrays([out["id"], out["week_idx"] - 52])
    out["seasonal_naive"] = lookup.reindex(keys).to_numpy()
    # Items younger than 1 year have no "last year" -> fall back to the 4-week average.
    out["seasonal_naive"] = out["seasonal_naive"].fillna(out["moving_avg_4w"])

    for c in ("naive_last_week", "moving_avg_4w", "seasonal_naive"):
        out[c] = out[c].fillna(0.0).astype(float)
    return out
