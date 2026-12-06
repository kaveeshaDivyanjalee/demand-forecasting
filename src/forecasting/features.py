"""STEP 2 - Feature engineering with PySpark window functions.

For every item-store-week we create:
  * lag features      sales 4, 5, 6, 8, 12, 26, 52 weeks ago
  * rolling features  mean / std of sales over the last 4..52 weeks (shifted by 4)
  * calendar          week of year, month, year, holidays (events), SNAP days
  * price             current price, price change, price vs. its own 52-week average
  * series info       store, department, item, how many weeks since launch

We also add 4 FUTURE weeks (sales unknown) for every series, so the final
model can forecast them with exactly the same feature code.

The leakage rule
----------------
We forecast up to 4 weeks ahead. Standing at the cut-off week T, the newest
sales we know are for week T. To forecast week T+4 we may only use
sales from week T or earlier. So every lag is >= 4 weeks, and every rolling
window ends 4 weeks back. Then one model can safely predict 1, 2, 3 or 4
weeks ahead. (This is called the "direct" strategy with a minimum lag.)
"""
from __future__ import annotations

import logging

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from .prep import ID_COLS

log = logging.getLogger(__name__)


def add_future_weeks(weekly: DataFrame, cal_weekly: DataFrame, horizon: int) -> DataFrame:
    """Append `horizon` empty future weeks to every series."""
    last_week = weekly.agg(F.max("week_start")).first()[0]

    # Last known row per series -> carry forward its static info and price.
    w_last = Window.partitionBy("id").orderBy(F.col("week_start").desc())
    last_rows = (
        weekly.withColumn("rn", F.row_number().over(w_last))
        .filter("rn = 1")
        .filter(F.col("week_start") == F.lit(last_week))  # skip discontinued items
        .select(*ID_COLS, "sell_price")
    )

    spark = weekly.sparkSession
    steps = spark.createDataFrame([(h,) for h in range(1, horizon + 1)], ["h"])
    future = last_rows.crossJoin(steps).withColumn(
        "week_start", F.date_add(F.lit(last_week), (F.col("h") * 7).cast("int"))
    )

    # Bring in known future events / SNAP days from the calendar (0 if unknown).
    cal = cal_weekly.select(
        "week_start", "event_days", "snap_CA_days", "snap_TX_days", "snap_WI_days"
    )
    future = future.join(cal, on="week_start", how="left")
    snap = (
        F.when(F.col("state_id") == "CA", F.col("snap_CA_days"))
        .when(F.col("state_id") == "TX", F.col("snap_TX_days"))
        .otherwise(F.col("snap_WI_days"))
    )
    future = future.select(
        *ID_COLS,
        "week_start",
        F.lit(None).cast("long").alias("sales"),
        "sell_price",
        F.coalesce(snap, F.lit(0)).cast("long").alias("snap_days"),
        F.coalesce(F.col("event_days"), F.lit(0)).cast("long").alias("event_days"),
        F.lit(True).alias("is_future"),
    )

    hist = weekly.select(
        *ID_COLS, "week_start", F.col("sales").cast("long"), "sell_price",
        F.col("snap_days").cast("long"), F.col("event_days").cast("long"),
        F.lit(False).alias("is_future"),
    )
    return hist.unionByName(future)


def add_features(df: DataFrame, cfg, start_date) -> DataFrame:
    min_lag = cfg.forecast.min_lag
    w = Window.partitionBy("id").orderBy("week_idx")

    df = df.withColumn("week_idx", (F.datediff("week_start", F.lit(start_date)) / 7).cast("int"))

    # --- lag features: "sales k weeks ago"
    for k in cfg.forecast.lags:
        df = df.withColumn(f"lag_{k}", F.lag("sales", k).over(w))

    # --- rolling features: windows END min_lag weeks back (no leakage)
    for win in cfg.forecast.rolling_windows:
        frame = w.rowsBetween(-(min_lag + win - 1), -min_lag)
        df = df.withColumn(f"roll_mean_{win}", F.avg("sales").over(frame))
        if win in (4, 13, 52):
            df = df.withColumn(f"roll_std_{win}", F.stddev("sales").over(frame))
            df = df.withColumn(f"roll_max_{win}", F.max("sales").over(frame))

    # Share of zero-sales weeks -> tells the model the item sells irregularly.
    frame13 = w.rowsBetween(-(min_lag + 12), -min_lag)
    df = df.withColumn(
        "zero_share_13", F.avg(F.when(F.col("sales") == 0, 1.0).otherwise(0.0)).over(frame13)
    )
    # Trend: recent level vs. longer level.
    df = df.withColumn("trend_4_26", F.col("roll_mean_4") / (F.col("roll_mean_26") + 1e-3))

    # --- calendar features
    df = (
        df.withColumn("week_of_year", F.weekofyear("week_start"))
        .withColumn("month", F.month("week_start"))
        .withColumn("year", F.year("week_start"))
        .withColumn("has_event", (F.col("event_days") > 0).cast("int"))
        # Events are planned in advance, so next/previous week's event is known too.
        .withColumn("event_next_week", F.coalesce(F.lead("event_days", 1).over(w), F.lit(0)))
        .withColumn("event_prev_week", F.coalesce(F.lag("event_days", 1).over(w), F.lit(0)))
    )

    # --- price features (prices are set by the retailer, so they are known ahead)
    w52_price = w.rowsBetween(-51, 0)
    df = (
        df.withColumn("price_change_1w", F.col("sell_price") / F.lag("sell_price", 1).over(w) - 1)
        .withColumn("price_rel_52w", F.col("sell_price") / F.avg("sell_price").over(w52_price))
        .withColumn("weeks_since_launch", F.col("week_idx") - F.min("week_idx").over(Window.partitionBy("id")))
    )
    return df


def run_features(spark: SparkSession, cfg) -> None:
    proc = cfg.data.processed_dir
    weekly = spark.read.parquet(str(proc / "weekly_sales.parquet"))
    cal_weekly = spark.read.parquet(str(proc / "calendar_weekly.parquet"))

    start_date = weekly.agg(F.min("week_start")).first()[0]
    df = add_future_weeks(weekly, cal_weekly, cfg.forecast.horizon_weeks)
    df = add_features(df, cfg, start_date)

    # Event names are handy for the dashboard and the business advice.
    df = df.join(cal_weekly.select("week_start", "event_names"), on="week_start", how="left")

    df.repartition("store_id").write.mode("overwrite").parquet(str(proc / "features.parquet"))
    log.info("Features written: %s rows", f"{spark.read.parquet(str(proc / 'features.parquet')).count():,}")


def feature_columns(cfg) -> list[str]:
    """The exact list of model inputs (used by training and the dashboard)."""
    cols = [f"lag_{k}" for k in cfg.forecast.lags]
    for win in cfg.forecast.rolling_windows:
        cols.append(f"roll_mean_{win}")
        if win in (4, 13, 52):
            cols += [f"roll_std_{win}", f"roll_max_{win}"]
    cols += [
        "zero_share_13", "trend_4_26",
        "week_of_year", "month", "year",
        "event_days", "has_event", "event_next_week", "event_prev_week", "snap_days",
        "sell_price", "price_change_1w", "price_rel_52w", "weeks_since_launch",
        "store_id", "state_id", "dept_id", "item_id",
    ]
    return cols


CATEGORICAL = ["store_id", "state_id", "dept_id", "item_id"]
