"""STEP 1 - PySpark data preparation.

Input  (M5 files from Kaggle, in data/raw):
    sales_train_evaluation.csv  one row per item-store, one column per day (d_1 ... d_1941)
    calendar.csv                one row per day: date, Walmart week, events, SNAP days
    sell_prices.csv             weekly price per store-item

Output (in data/processed):
    weekly_sales.parquet        one row per item-store-week (clean, long format)
    calendar_weekly.parquet     one row per week: events and SNAP days (also future weeks)

Why Spark? The daily table is ~59 million rows after "unpivoting".
Pandas would need a lot of RAM. Spark works in parallel, in chunks,
and the same code scales to a Databricks cluster.
"""
from __future__ import annotations

import logging
import time

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

log = logging.getLogger(__name__)

ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]


def read_raw(spark: SparkSession, cfg):
    raw = cfg.data.raw_dir
    # inferSchema=False: the sales file has ~1,950 columns. Guessing types
    # would read the whole file twice. We cast to int after unpivoting instead.
    sales = spark.read.csv(str(raw / "sales_train_evaluation.csv"), header=True, inferSchema=False)
    calendar = spark.read.csv(str(raw / "calendar.csv"), header=True, inferSchema=True)
    prices = spark.read.csv(str(raw / "sell_prices.csv"), header=True, inferSchema=True)
    return sales, calendar, prices


def filter_scope(sales: DataFrame, cfg) -> DataFrame:
    """Keep only the categories / stores chosen in the config (smaller = faster)."""
    if cfg.data.categories:
        sales = sales.filter(F.col("cat_id").isin(cfg.data.categories))
    if cfg.data.stores:
        sales = sales.filter(F.col("store_id").isin(cfg.data.stores))
    return sales


def wide_to_long(sales: DataFrame) -> DataFrame:
    """d_1 ... d_N columns -> rows. (id, d, sales)

    DataFrame.unpivot is the modern Spark (3.4+) way to "melt" a table.
    """
    day_cols = [c for c in sales.columns if c.startswith("d_")]
    long = sales.unpivot(ID_COLS, day_cols, "d", "sales")
    return long.withColumn("sales", F.col("sales").cast("int"))


def build_daily(sales_long: DataFrame, calendar: DataFrame) -> DataFrame:
    cal = calendar.select(
        "d",
        F.to_date("date").alias("date"),
        "wm_yr_wk",
        "event_name_1",
        "event_name_2",
        "snap_CA",
        "snap_TX",
        "snap_WI",
    )
    daily = sales_long.join(F.broadcast(cal), on="d", how="inner")

    # SNAP = US food-stamp days. Each state has its own days.
    snap = (
        F.when(F.col("state_id") == "CA", F.col("snap_CA"))
        .when(F.col("state_id") == "TX", F.col("snap_TX"))
        .when(F.col("state_id") == "WI", F.col("snap_WI"))
        .otherwise(F.lit(0))
    )
    return daily.withColumn("snap", snap.cast("int")).withColumn(
        "is_event", F.col("event_name_1").isNotNull().cast("int")
    )


def daily_to_weekly(daily: DataFrame) -> DataFrame:
    """Sum days into Walmart weeks (Saturday -> Friday)."""
    weekly = daily.groupBy(*ID_COLS, "wm_yr_wk").agg(
        F.sum("sales").alias("sales"),
        F.min("date").alias("week_start"),
        F.count("*").alias("n_days"),
        F.sum("snap").alias("snap_days"),
        F.sum("is_event").alias("event_days"),
    )
    # The last week in the file is only partly filled -> drop incomplete weeks,
    # otherwise the model would think sales suddenly crashed.
    return weekly.filter(F.col("n_days") == 7).drop("n_days")


def add_prices(weekly: DataFrame, prices: DataFrame) -> DataFrame:
    """Join prices and remove the weeks before an item was launched.

    In M5 an item has no price before it is sold in a store. Those early
    zeros are "not on the shelf", not "nobody wanted it". Keeping them
    would teach the model wrong things.
    """
    w = weekly.join(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")

    by_id = Window.partitionBy("id")
    first_price_week = F.min(F.when(F.col("sell_price").isNotNull(), F.col("week_start"))).over(by_id)
    w = w.withColumn("launch_week", first_price_week).filter(F.col("week_start") >= F.col("launch_week"))

    # Fill rare price gaps with the last known price (forward fill).
    ffill = Window.partitionBy("id").orderBy("week_start").rowsBetween(Window.unboundedPreceding, 0)
    w = w.withColumn("sell_price", F.last("sell_price", ignorenulls=True).over(ffill))
    return w.drop("launch_week")


def build_calendar_weekly(calendar: DataFrame) -> DataFrame:
    """Week-level calendar. M5's calendar runs 28 days past the sales, so it
    also gives us event information for the future weeks we will forecast."""
    cal = calendar.withColumn("date", F.to_date("date"))
    names = F.concat_ws(", ", F.array_distinct(F.flatten(F.collect_list(
        F.array_compact(F.array("event_name_1", "event_name_2"))
    ))))
    return cal.groupBy("wm_yr_wk").agg(
        F.min("date").alias("week_start"),
        F.count("*").alias("n_days"),
        F.sum(F.col("event_name_1").isNotNull().cast("int")).alias("event_days"),
        names.alias("event_names"),
        F.sum("snap_CA").alias("snap_CA_days"),
        F.sum("snap_TX").alias("snap_TX_days"),
        F.sum("snap_WI").alias("snap_WI_days"),
    )


def run_prep(spark: SparkSession, cfg) -> None:
    t0 = time.time()
    out = cfg.data.processed_dir
    out.mkdir(parents=True, exist_ok=True)

    sales, calendar, prices = read_raw(spark, cfg)
    sales = filter_scope(sales, cfg)

    daily = build_daily(wide_to_long(sales), calendar)
    weekly = add_prices(daily_to_weekly(daily), prices)
    weekly = weekly.select(
        *ID_COLS, "wm_yr_wk", "week_start", "sales", "sell_price", "snap_days", "event_days"
    )

    weekly.repartition("store_id").write.mode("overwrite").parquet(str(out / "weekly_sales.parquet"))
    build_calendar_weekly(calendar).write.mode("overwrite").parquet(str(out / "calendar_weekly.parquet"))

    saved = spark.read.parquet(str(out / "weekly_sales.parquet"))
    n_rows, n_series = saved.count(), saved.select("id").distinct().count()
    log.info("Prep done: %s weekly rows, %s series, %.1fs", f"{n_rows:,}", f"{n_series:,}", time.time() - t0)
