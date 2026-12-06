"""STEP 4 - Turn numbers into business advice.

Rule-based first (always works, fully explainable). Optionally a LOCAL LLM
(Ollama, free, no API key) rewrites the facts as a short manager summary.
The LLM never invents numbers - it only rephrases the facts we pass in.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

FEATURE_LABELS = {
    "lag_4": "sales 4 weeks ago", "lag_5": "sales 5 weeks ago", "lag_6": "sales 6 weeks ago",
    "lag_8": "sales 8 weeks ago", "lag_12": "sales 12 weeks ago", "lag_26": "sales half a year ago",
    "lag_52": "sales same week last year",
    "roll_mean_4": "recent 4-week average", "roll_mean_8": "8-week average",
    "roll_mean_13": "3-month average", "roll_mean_26": "6-month average", "roll_mean_52": "1-year average",
    "roll_std_4": "recent ups and downs", "roll_std_13": "3-month ups and downs",
    "roll_std_52": "1-year ups and downs",
    "roll_max_4": "recent peak week", "roll_max_13": "3-month peak week", "roll_max_52": "1-year peak week",
    "zero_share_13": "weeks with no sales", "trend_4_26": "recent trend",
    "week_of_year": "time of year", "month": "month", "year": "year",
    "event_days": "holiday/event days this week", "has_event": "holiday/event this week",
    "event_next_week": "holiday next week", "event_prev_week": "holiday last week",
    "snap_days": "SNAP (food-stamp) days", "sell_price": "price",
    "price_change_1w": "price change vs last week", "price_rel_52w": "price vs its usual price",
    "weeks_since_launch": "how new the item is",
    "store_id": "store", "state_id": "state", "dept_id": "department", "item_id": "item",
}


@dataclass
class Advice:
    headline: str
    bullets: list[str] = field(default_factory=list)
    facts: dict = field(default_factory=dict)
    order_plan: pd.DataFrame | None = None


def order_plan(fc: pd.DataFrame, service_level: str = "P90") -> pd.DataFrame:
    """Suggested order per week = expected demand (P50) + safety stock.
    Safety stock = P90 - P50, i.e. enough stock in about 9 of 10 weeks."""
    plan = fc[["week_start", "p10", "p50", "p90", "event_names"]].copy().sort_values("week_start")
    plan["safety_stock"] = (plan["p90"] - plan["p50"]).clip(lower=0) if service_level == "P90" else 0.0
    plan["suggested_order"] = np.ceil(plan["p50"] + plan["safety_stock"]).astype(int)
    return plan


def build_advice(hist: pd.DataFrame, fc: pd.DataFrame, item_label: str) -> Advice:
    hist = hist.sort_values("week_start")
    fc = fc.sort_values("week_start")
    last4 = hist.tail(4)["sales"]
    recent_avg = float(last4.mean()) if len(last4) else 0.0
    next_total = float(fc["p50"].sum())
    recent_total = recent_avg * len(fc)
    change = (next_total / recent_total - 1) * 100 if recent_total > 0 else np.nan

    # Same 4 weeks last year (if we have them)
    ly = hist[hist["week_start"].isin(fc["week_start"] - pd.Timedelta(weeks=52))]["sales"]
    yoy = (next_total / ly.sum() - 1) * 100 if len(ly) == len(fc) and ly.sum() > 0 else np.nan

    zero_share = float((hist.tail(13)["sales"] == 0).mean()) if len(hist) else 0.0
    width = float(((fc["p90"] - fc["p10"]) / fc["p50"].clip(lower=0.5)).mean())

    bullets: list[str] = []

    # 1. Holiday weeks
    normal = fc.loc[fc["event_days"].fillna(0) == 0, "p50"]
    normal_level = float(normal.mean()) if len(normal) else recent_avg
    for _, r in fc[fc["event_days"].fillna(0) > 0].iterrows():
        lift = (r["p50"] / normal_level - 1) * 100 if normal_level > 0 else np.nan
        name = r["event_names"] or "holiday"
        date = pd.Timestamp(r["week_start"]).strftime("%d %b %Y")
        if np.isfinite(lift) and lift >= 10:
            bullets.append(f"Order about {lift:.0f}% more stock before the {name} week (starts {date}).")
        elif np.isfinite(lift) and lift <= -10:
            bullets.append(f"Demand is expected to drop about {abs(lift):.0f}% in the {name} week "
                           f"(starts {date}) - order less to avoid waste.")
        else:
            bullets.append(f"The {name} week (starts {date}) does not change demand much for this item.")

    # 2. Overall direction
    if np.isfinite(change):
        if change >= 15:
            bullets.append(f"Demand is rising: next 4 weeks are about {change:.0f}% above the last 4 weeks. "
                           "Increase regular orders.")
        elif change <= -15:
            bullets.append(f"Demand is falling: next 4 weeks are about {abs(change):.0f}% below the last 4 weeks. "
                           "Reduce orders - for food this avoids spoilage.")
        else:
            bullets.append(f"Demand is stable (change {change:+.0f}% vs the last 4 weeks). Keep normal orders.")

    # 3. Risk
    if zero_share >= 0.4:
        bullets.append(f"This item sells irregularly ({zero_share:.0%} of recent weeks had zero sales). "
                       "Keep a small buffer instead of large orders.")
    if width > 1.5:
        bullets.append("The forecast range is wide (high uncertainty). Review this item every week.")

    plan = order_plan(fc)
    bullets.append(f"Suggested total order for 4 weeks: {int(plan['suggested_order'].sum())} units "
                   f"(expected demand {next_total:.0f} + safety stock {plan['safety_stock'].sum():.0f}).")

    headline = (f"{item_label}: about {next_total:.0f} units expected in the next 4 weeks"
                + (f" ({change:+.0f}% vs last 4 weeks)." if np.isfinite(change) else "."))
    facts = {
        "item": item_label,
        "expected_units_next_4_weeks": round(next_total, 1),
        "change_vs_last_4_weeks_%": None if not np.isfinite(change) else round(change, 1),
        "change_vs_same_weeks_last_year_%": None if not np.isfinite(yoy) else round(yoy, 1),
        "share_of_zero_sales_weeks_recently": round(zero_share, 2),
        "weekly_forecast": [
            {"week_start": pd.Timestamp(r.week_start).strftime("%Y-%m-%d"), "p50": round(r.p50, 1),
             "p90": round(r.p90, 1), "event": r.event_names or ""}
            for r in fc.itertuples()
        ],
        "suggested_total_order": int(plan["suggested_order"].sum()),
        "rule_based_advice": bullets,
    }
    return Advice(headline=headline, bullets=bullets, facts=facts, order_plan=plan)


def explain_drivers(drivers: pd.DataFrame) -> list[str]:
    """Plain-English list of what pushed the forecast up or down."""
    agg = drivers.groupby("feature")["contribution"].mean().sort_values(key=np.abs, ascending=False).head(5)
    lines = []
    for feat, val in agg.items():
        label = FEATURE_LABELS.get(feat, feat)
        lines.append(f"{'↑' if val > 0 else '↓'} {label} {'pushes the forecast up' if val > 0 else 'pulls the forecast down'}")
    return lines
