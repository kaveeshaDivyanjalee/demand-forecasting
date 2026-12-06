"""Command-line entry point.

    python -m forecasting.pipeline --stage all        # everything
    python -m forecasting.pipeline --stage prep       # Spark: raw CSV -> weekly Parquet
    python -m forecasting.pipeline --stage features   # Spark: lags, rolling, calendar
    python -m forecasting.pipeline --stage train      # backtest + final forecast
"""
from __future__ import annotations

import argparse
import logging

from .config import load_config


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="M5 demand forecasting pipeline")
    ap.add_argument("--stage", choices=["prep", "features", "spark", "train", "all"], default="all")
    ap.add_argument("--config", default=None, help="path to a config YAML")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("py4j", "cmdstanpy", "prophet"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    cfg = load_config(args.config)

    if args.stage in ("prep", "features", "spark", "all"):
        from .features import run_features
        from .prep import run_prep
        from .spark_session import get_spark

        spark = get_spark(cfg)
        spark.sparkContext.setLogLevel("ERROR")
        if args.stage in ("prep", "spark", "all"):
            run_prep(spark, cfg)
        if args.stage in ("features", "spark", "all"):
            run_features(spark, cfg)
        spark.stop()

    if args.stage in ("train", "all"):
        from .train import run_train
        run_train(cfg)


if __name__ == "__main__":
    main()
