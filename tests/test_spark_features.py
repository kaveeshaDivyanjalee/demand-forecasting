"""The most important test: features must never use future sales (leakage)."""
import datetime as dt

import pytest

pyspark = pytest.importorskip("pyspark")

from forecasting.config import load_config
from forecasting.features import add_features


@pytest.fixture(scope="module")
def spark():
    from pyspark.sql import SparkSession
    s = SparkSession.builder.master("local[1]").appName("test").config("spark.ui.enabled", "false").getOrCreate()
    yield s
    s.stop()


def test_lags_and_rolling_only_look_back(spark):
    cfg = load_config()
    start = dt.date(2015, 1, 3)
    rows = [("a", "FOODS_1_001", "FOODS_1", "FOODS", "CA_1", "CA", start + dt.timedelta(weeks=i),
             i, 2.0, 0, 0, False) for i in range(70)]
    cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id", "week_start",
            "sales", "sell_price", "snap_days", "event_days", "is_future"]
    df = add_features(spark.createDataFrame(rows, cols), cfg, start).toPandas().set_index("week_idx")

    t = 60  # sales at week t == t, so expected values are easy to compute
    assert df.loc[t, "lag_4"] == t - 4
    assert df.loc[t, "lag_52"] == t - 52
    assert df.loc[t, "roll_mean_4"] == pytest.approx((56 + 55 + 54 + 53) / 4)  # weeks t-4 .. t-7
    # Nothing at week t may "see" week t-3 or later:
    for col in [c for c in df.columns if c.startswith(("lag_", "roll_max_"))]:
        assert df.loc[t, col] <= t - cfg.forecast.min_lag
