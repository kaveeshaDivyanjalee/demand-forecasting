"""LightGBM - one gradient-boosted tree model for ALL series together.

Why one "global" model? It learns patterns shared across thousands of
items (holiday lift, price effects, seasonality) - this is how the top
M5 competition solutions won.

Objective = Tweedie: sales are counts, never negative, often zero.
Tweedie is built for exactly that shape of data.

We also train two quantile models (10% and 90%) to get a forecast RANGE.
The 90% value is useful for safety stock: "enough stock 9 weeks out of 10".
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..features import CATEGORICAL


def _params(cfg, objective: str | None = None, alpha: float | None = None) -> dict:
    c = cfg.lightgbm
    p = {
        "objective": objective or c.objective,
        "learning_rate": c.learning_rate,
        "num_leaves": c.num_leaves,
        "min_data_in_leaf": c.min_data_in_leaf,
        "feature_fraction": c.feature_fraction,
        "bagging_fraction": c.bagging_fraction,
        "bagging_freq": c.bagging_freq,
        "lambda_l2": c.lambda_l2,
        "num_threads": c.num_threads,
        "seed": cfg.evaluation.random_seed,
        "verbose": -1,
    }
    if p["objective"] == "tweedie":
        p["tweedie_variance_power"] = c.tweedie_variance_power
        p["metric"] = "rmse"
    if alpha is not None:
        p["alpha"] = alpha
        p["metric"] = "quantile"
    return p


def _dataset(df: pd.DataFrame, features: list[str], reference=None) -> lgb.Dataset:
    return lgb.Dataset(
        df[features], label=df["sales"], categorical_feature=CATEGORICAL,
        reference=reference, free_raw_data=False,
    )


def fit_with_early_stopping(train: pd.DataFrame, features, cfg, horizon: int):
    """Hold out the LAST `horizon` weeks of the training data as a validation
    set (time-based, never random) to choose the number of trees."""
    last = train["week_idx"].max()
    tr, va = train[train["week_idx"] <= last - horizon], train[train["week_idx"] > last - horizon]
    dtr = _dataset(tr, features)
    dva = _dataset(va, features, reference=dtr)
    model = lgb.train(
        _params(cfg), dtr,
        num_boost_round=cfg.lightgbm.num_boost_round,
        valid_sets=[dva],
        callbacks=[lgb.early_stopping(cfg.lightgbm.early_stopping_rounds, verbose=False)],
    )
    return model, model.best_iteration


def fit_fixed(train: pd.DataFrame, features, cfg, n_rounds: int, objective=None, alpha=None):
    return lgb.train(_params(cfg, objective, alpha), _dataset(train, features), num_boost_round=n_rounds)


def predict(model, df: pd.DataFrame, features) -> np.ndarray:
    return np.clip(model.predict(df[features]), 0, None)


def fit_quantiles(train, features, cfg, n_rounds) -> dict:
    return {
        q: fit_fixed(train, features, cfg, n_rounds, objective="quantile", alpha=q)
        for q in (0.1, 0.9)
    }
