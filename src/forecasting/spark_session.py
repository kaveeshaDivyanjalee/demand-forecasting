"""Create one local Spark session.

On Colab / your laptop Spark runs in "local mode": one machine,
all CPU cores. The same code runs unchanged on a Databricks cluster.
"""
from __future__ import annotations

import os

from pyspark.sql import SparkSession


def get_spark(cfg) -> SparkSession:
    # On Databricks a session already exists - reuse it.
    if os.environ.get("DATABRICKS_RUNTIME_VERSION"):
        return SparkSession.builder.getOrCreate()

    return (
        SparkSession.builder.appName(cfg.spark.app_name)
        .master("local[*]")
        .config("spark.driver.memory", cfg.spark.driver_memory)
        .config("spark.sql.shuffle.partitions", str(cfg.spark.shuffle_partitions))
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
