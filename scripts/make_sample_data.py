"""Create a SMALL fake dataset in the exact M5 file format.

Use it to test the whole pipeline in 2-3 minutes before you download the
real M5 data from Kaggle. The numbers are simulated (seasonality, holidays,
SNAP days, price promotions, item launches, Christmas closure), so the
results are NOT real Walmart results - never report them on your CV.

    python scripts/make_sample_data.py --items-per-dept 8 --days 1941
"""
from __future__ import annotations

import argparse
from pathlib import Path

import holidays
import numpy as np
import pandas as pd
from dateutil.easter import easter

DEPTS = {"FOODS": 3, "HOUSEHOLD": 2, "HOBBIES": 2}
STORES = {"CA": 4, "TX": 3, "WI": 3}
SNAP = {"CA": set(range(1, 11)), "TX": {1, 3, 5, 6, 7, 9, 11, 12, 15}, "WI": {2, 3, 5, 6, 8, 9, 11, 12, 14, 15}}


def make_calendar(start: str, n_days: int) -> pd.DataFrame:
    dates = pd.date_range(start, periods=n_days, freq="D")
    week_num = (np.arange(n_days) // 7)
    fy = 11 + week_num // 52
    wm_yr_wk = 100000 + fy * 100 + (week_num % 52) + 1

    us = holidays.US(years=range(dates[0].year, dates[-1].year + 1))
    names = {pd.Timestamp(d): n for d, n in us.items()}
    for y in range(dates[0].year, dates[-1].year + 1):
        names[pd.Timestamp(easter(y))] = "Easter"
        names[pd.Timestamp(f"{y}-02-14")] = "ValentinesDay"
        names[pd.Timestamp(f"{y}-10-31")] = "Halloween"
    ev = [names.get(d) for d in dates]

    cal = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "wm_yr_wk": wm_yr_wk,
        "weekday": dates.day_name(),
        "wday": (dates.dayofweek + 2) % 7 + 1,
        "month": dates.month,
        "year": dates.year,
        "d": [f"d_{i + 1}" for i in range(n_days)],
        "event_name_1": ev,
        "event_type_1": [None if e is None else ("Religious" if e == "Easter" else "National") for e in ev],
        "event_name_2": None,
        "event_type_2": None,
    })
    for st, days in SNAP.items():
        cal[f"snap_{st}"] = dates.day.isin(days).astype(int)
    return cal


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--items-per-dept", type=int, default=8)
    ap.add_argument("--days", type=int, default=1941)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    cal_full = make_calendar("2011-01-29", a.days + 28)  # calendar runs 28 days past sales, like M5
    cal = cal_full.iloc[: a.days]
    dates = pd.to_datetime(cal["date"])
    doy = dates.dt.dayofyear.to_numpy()
    dow = dates.dt.dayofweek.to_numpy()
    week_ids = cal["wm_yr_wk"].to_numpy()
    uniq_weeks = np.unique(cal_full["wm_yr_wk"])
    ev = cal["event_name_1"].fillna("").to_numpy()

    rows, price_rows = [], []
    for cat, n_dept in DEPTS.items():
        for d in range(1, n_dept + 1):
            dept = f"{cat}_{d}"
            for i in range(1, a.items_per_dept + 1):
                item = f"{dept}_{i:03d}"
                base_price = round(float(rng.uniform(1, 12)), 2)
                item_level = rng.lognormal(0.3, 1.0)
                launch = int(rng.choice([0, 0, 0, rng.integers(100, a.days // 2)]))
                season_amp = rng.uniform(0.05, 0.35)
                season_phase = rng.uniform(0, 2 * np.pi)
                trend = rng.normal(0, 0.15) / a.days
                for st, n_store in STORES.items():
                    for s in range(1, n_store + 1):
                        store = f"{st}_{s}"
                        level = item_level * rng.uniform(0.6, 1.5)

                        # Weekly prices with occasional promotions (10-25% off)
                        n_w = len(uniq_weeks)
                        promo = rng.random(n_w) < 0.08
                        wprice = np.round(base_price * np.where(promo, 1 - rng.uniform(0.1, 0.25, n_w), 1.0), 2)
                        price_map = dict(zip(uniq_weeks, wprice, strict=True))
                        first_week = week_ids[launch]
                        for wk, pr in zip(uniq_weeks, wprice, strict=True):
                            if wk >= first_week:
                                price_rows.append((store, item, int(wk), float(pr)))

                        price_day = np.array([price_map[w] for w in week_ids])
                        lam = (
                            level
                            * (1 + season_amp * np.sin(2 * np.pi * doy / 365.25 + season_phase))
                            * np.where(dow >= 5, 1.25, 0.92)
                            * (1 + trend * np.arange(a.days) * a.days / 365)
                            * (price_day / base_price) ** -1.6
                        )
                        if cat == "FOODS":
                            lam *= 1 + 0.18 * cal[f"snap_{st}"].to_numpy()
                        # Holiday effects: build-up before Thanksgiving / Christmas, dip on the day
                        for k, name in enumerate(ev):
                            if name in ("Thanksgiving", "Christmas Day", "Easter", "Independence Day"):
                                lo = max(0, k - 6)
                                lam[lo:k] *= 1.35 if cat == "FOODS" else 1.15
                            if name == "Christmas Day":
                                lam[k] = 0  # store closed, like real M5 data
                        lam = np.clip(lam, 0, None)
                        sales = rng.poisson(lam)
                        sales[:launch] = 0
                        rows.append([f"{item}_{store}_evaluation", item, dept, cat, store, st, *sales])

    cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"] + [f"d_{k + 1}" for k in range(a.days)]
    pd.DataFrame(rows, columns=cols).to_csv(out / "sales_train_evaluation.csv", index=False)
    pd.DataFrame(price_rows, columns=["store_id", "item_id", "wm_yr_wk", "sell_price"]).to_csv(
        out / "sell_prices.csv", index=False)
    cal_full.to_csv(out / "calendar.csv", index=False)
    print(f"Wrote {len(rows)} series x {a.days} days to {out}")


if __name__ == "__main__":
    main()
