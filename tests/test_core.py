"""Fast unit tests (no Spark). Run: pytest -q"""
import numpy as np
import pandas as pd
import pytest

from forecasting.advice import build_advice
from forecasting.config import load_config, validate_config
from forecasting.metrics import mae, mape, rmse, wape
from forecasting.models.baselines import predict_baselines
from forecasting.validation import make_folds


def test_metrics_basic():
    y, p = [10, 0, 5], [8, 1, 5]
    assert mae(y, p) == pytest.approx(1.0)
    assert rmse(y, p) == pytest.approx(np.sqrt(5 / 3))
    assert mape(y, p) == pytest.approx(10.0)          # the zero week is skipped
    assert wape(y, p) == pytest.approx(3 / 15 * 100)


def test_folds_are_in_the_past_and_do_not_overlap():
    folds = make_folds(last_hist_week=100, n_folds=3, horizon=4, step=4)
    assert [f.cutoff for f in folds] == [88, 92, 96]
    for f in folds:
        assert f.test_start == f.cutoff + 1 and f.test_end == f.cutoff + 4
    assert folds[-1].test_end == 100


def test_config_rejects_leaky_lags():
    cfg = load_config()
    cfg.forecast.min_lag = 2
    with pytest.raises(ValueError):
        validate_config(cfg)


def test_baselines():
    hist = pd.DataFrame({"id": "a", "week_idx": range(60), "sales": np.arange(60, dtype=float)})
    test = pd.DataFrame({"id": ["a", "a"], "week_idx": [56, 57]})
    out = predict_baselines(hist, test, cutoff=55)
    assert (out["naive_last_week"] == 55).all()
    assert (out["moving_avg_4w"] == np.mean([52, 53, 54, 55])).all()
    assert out["seasonal_naive"].tolist() == [4.0, 5.0]   # 52 weeks earlier


def test_advice_flags_holiday_and_builds_plan():
    weeks = pd.date_range("2016-01-02", periods=60, freq="7D")
    hist = pd.DataFrame({"week_start": weeks, "sales": 10.0})
    fut = pd.date_range(weeks[-1] + pd.Timedelta(days=7), periods=4, freq="7D")
    fc = pd.DataFrame({"week_start": fut, "p10": 8.0, "p50": [10, 15, 10, 10], "p90": 12.0,
                       "event_days": [0, 1, 0, 0], "event_names": ["", "Thanksgiving", "", ""]})
    adv = build_advice(hist, fc, "X")
    assert any("50% more stock before the Thanksgiving" in b for b in adv.bullets)
    assert len(adv.order_plan) == 4 and (adv.order_plan["suggested_order"] >= adv.order_plan["p50"]).all()
