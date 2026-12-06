"""Error metrics. Lower is better for all of them.

MAE   mean absolute error           "on average we are off by X units"
RMSE  root mean squared error       like MAE but punishes big misses more
MAPE  mean absolute percentage err  "on average we are off by X %"
      Problem: dividing by 0 sales is impossible, so we compute it only on
      weeks with sales > 0. On data with many zeros MAPE can mislead.
WAPE  weighted absolute % error     sum(|error|) / sum(actual).
      The retail-industry favourite: no divide-by-zero, big sellers count more.
Bias  sum(pred - actual) / sum(actual).  > 0 = we over-forecast (too much stock)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def mape(y, p) -> float:
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    mask = y > 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs(y[mask] - p[mask]) / y[mask]) * 100)


def wape(y, p) -> float:
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    denom = np.sum(np.abs(y))
    return float(np.sum(np.abs(y - p)) / denom * 100) if denom else float("nan")


def bias(y, p) -> float:
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    denom = np.sum(y)
    return float(np.sum(p - y) / denom * 100) if denom else float("nan")


def all_metrics(y, p) -> dict:
    return {
        "MAE": mae(y, p),
        "RMSE": rmse(y, p),
        "MAPE_%": mape(y, p),
        "WAPE_%": wape(y, p),
        "Bias_%": bias(y, p),
    }


def comparison_table(preds: pd.DataFrame, model_cols: list[str], baseline: str) -> pd.DataFrame:
    """One clear table: one row per model, plus % improvement vs. the baseline."""
    rows = []
    for m in model_cols:
        sub = preds.dropna(subset=[m])
        rows.append({"model": m, **all_metrics(sub["sales"], sub[m]), "n_rows": len(sub)})
    table = pd.DataFrame(rows).set_index("model")
    base = table.loc[baseline]
    for metric in ("MAE", "RMSE", "MAPE_%", "WAPE_%"):
        table[f"{metric}_vs_{baseline}"] = (1 - table[metric] / base[metric]) * 100
    return table.sort_values("WAPE_%")
