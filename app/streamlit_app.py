"""Streamlit dashboard - choose a product and see its 4-week forecast.

Run:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import duckdb
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forecasting.advice import FEATURE_LABELS, build_advice, explain_drivers
from forecasting.config import load_config
from forecasting.llm import ollama_available, summarize

st.set_page_config(page_title="Demand Forecasting", page_icon="📦", layout="wide")

CFG = load_config()
OUT = CFG.data.output_dir
INK, ACCENT, BAND, MUTED, WARN = "#1f2937", "#0f766e", "rgba(15,118,110,0.18)", "#94a3b8", "#c2410c"

if not (OUT / "forecast.parquet").exists():
    st.error("No results yet. Run the pipeline first:  `python -m forecasting.pipeline --stage all`")
    st.stop()


# ---------------------------------------------------------------- data access
@st.cache_resource
def db() -> duckdb.DuckDBPyConnection:
    """DuckDB reads Parquet files directly with SQL - fast, no server, no loading everything."""
    con = duckdb.connect()
    for name in ("forecast", "history", "backtest", "drivers"):
        con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet('{(OUT / f'{name}.parquet').as_posix()}')")
    return con


@st.cache_data
def q(sql: str, *params) -> pd.DataFrame:
    return db().execute(sql, list(params)).df()


@st.cache_data
def run_info() -> dict:
    return json.loads((OUT / "run_info.json").read_text())


@st.cache_data
def csv(name: str) -> pd.DataFrame:
    return pd.read_csv(OUT / name)


def pct(x) -> str:
    return "–" if pd.isna(x) else f"{x:+.1f}%"


info = run_info()
# Products sorted by expected volume, so the best sellers appear first in the list.
catalog = q("SELECT store_id, dept_id, item_id, id, SUM(p50) AS vol FROM forecast "
            "GROUP BY ALL ORDER BY store_id, dept_id, vol DESC")

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### 📦 Demand Forecasting")
    st.caption(f"{info['n_series']:,} item-store series · data to {info['last_week']}")
    store = st.selectbox("Store", sorted(catalog["store_id"].unique()))
    depts = sorted(catalog.loc[catalog["store_id"] == store, "dept_id"].unique())
    dept = st.selectbox("Department", depts)
    items = catalog[(catalog["store_id"] == store) & (catalog["dept_id"] == dept)]
    item = st.selectbox("Product", items["item_id"].tolist())
    sid = items.loc[items["item_id"] == item, "id"].iloc[0]
    st.divider()
    show_backtest = st.toggle("Show past test forecasts", value=True,
                              help="What the model predicted for weeks it had not seen (time-based backtest).")
    use_llm = st.toggle("AI summary (local Ollama)", value=CFG.llm.enabled,
                        help="Free local LLM. No API key. Falls back to rule-based advice.")

tab_fc, tab_models, tab_store, tab_about = st.tabs(
    ["🔮 Forecast", "📊 Model comparison", "🏬 Store overview", "ℹ️ How it works"])

# ================================================================= FORECAST TAB
with tab_fc:
    hist = q("SELECT week_start, sales, sell_price, event_names FROM history WHERE id = ? ORDER BY week_start", sid)
    fc = q("SELECT * FROM forecast WHERE id = ? ORDER BY week_start", sid)
    bt = q("SELECT week_start, fold, sales, lightgbm, seasonal_naive FROM backtest WHERE id = ? ORDER BY week_start", sid)
    drv = q("SELECT * FROM drivers WHERE id = ?", sid)
    for d in (hist, fc, bt):
        d["week_start"] = pd.to_datetime(d["week_start"])

    adv = build_advice(hist, fc, f"{item} at {store}")
    st.markdown(f"## {item} · {store}")
    st.caption(adv.headline)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Next 4 weeks (expected)", f"{fc['p50'].sum():,.0f} units",
              pct(adv.facts["change_vs_last_4_weeks_%"]) + " vs last 4 wks")
    c2.metric("Suggested order (4 wks)", f"{adv.facts['suggested_total_order']:,} units",
              help="Expected demand + safety stock (P90 - P50)")
    c3.metric("vs same weeks last year", pct(adv.facts["change_vs_same_weeks_last_year_%"]))
    c4.metric("Current price", f"${fc['sell_price'].iloc[0]:.2f}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["week_start"], y=hist["sales"], name="Actual sales",
                             mode="lines", line=dict(color=INK, width=1.6)))
    if show_backtest and len(bt):
        for f, g in bt.groupby("fold"):
            fig.add_trace(go.Scatter(x=g["week_start"], y=g["lightgbm"], mode="lines+markers",
                                     name="Past test forecast", legendgroup="bt", showlegend=bool(f == bt["fold"].min()),
                                     line=dict(color=WARN, width=1.5, dash="dot"), marker=dict(size=4)))
    # connect last actual to first forecast
    bridge_x = [hist["week_start"].iloc[-1]] + fc["week_start"].tolist()
    last = hist["sales"].iloc[-1]
    fig.add_trace(go.Scatter(x=bridge_x + bridge_x[::-1],
                             y=[last] + fc["p90"].tolist() + fc["p10"].tolist()[::-1] + [last],
                             fill="toself", fillcolor=BAND, line=dict(width=0), mode="lines", name="Likely range (P10–P90)",
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=bridge_x, y=[last] + fc["p50"].tolist(), name="Forecast (P50)",
                             mode="lines+markers", line=dict(color=ACCENT, width=3), marker=dict(size=7)))
    for _, r in pd.concat([hist, fc])[lambda d: d["event_names"].fillna("") != ""].iterrows():
        fig.add_vline(x=r["week_start"], line=dict(color=MUTED, width=1, dash="dot"))
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified",
                      legend=dict(orientation="h", y=1.08, x=0), plot_bgcolor="rgba(0,0,0,0)",
                      yaxis_title="Units per week", xaxis=dict(range=[hist["week_start"].iloc[-1] - pd.Timedelta(weeks=52),
                                                                      fc["week_start"].iloc[-1] + pd.Timedelta(days=4)]))
    fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.06))
    st.plotly_chart(fig, width="stretch")
    st.caption("Dotted grey lines = holiday / event weeks. Drag the slider to see older history.")

    left, right = st.columns([3, 2])
    with left:
        st.markdown("#### 🧭 Business advice")
        summary = None
        if use_llm:
            if ollama_available(CFG.llm.base_url):
                with st.spinner("Local LLM is writing a summary…"):
                    summary = summarize(adv.facts, CFG.llm.base_url, CFG.llm.model, CFG.llm.timeout_seconds)
            else:
                st.caption("Ollama is not running, so showing rule-based advice. "
                           "Start it with `ollama serve` to get an AI summary.")
        if summary:
            st.info(summary, icon="🤖")
        for b in adv.bullets:
            st.markdown(f"- {b}")

        st.markdown("#### 🗓️ Weekly order plan")
        plan = adv.order_plan.assign(
            week=lambda d: pd.to_datetime(d["week_start"]).dt.strftime("%d %b %Y"),
            event=lambda d: d["event_names"].fillna(""),
        )[["week", "event", "p10", "p50", "p90", "safety_stock", "suggested_order"]]
        st.dataframe(plan.rename(columns={"p10": "Low (P10)", "p50": "Expected (P50)", "p90": "High (P90)",
                                          "safety_stock": "Safety stock", "suggested_order": "Order"}),
                     hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.1f")
                                    for c in ("Low (P10)", "Expected (P50)", "High (P90)", "Safety stock")})
        st.download_button("Download order plan (CSV)", plan.to_csv(index=False), f"order_plan_{item}_{store}.csv")
    with right:
        st.markdown("#### 🔍 Why this forecast?")
        st.caption("What moves this item's forecast compared with an average product (from LightGBM contributions).")
        for line in explain_drivers(drv):
            st.markdown(f"- {line}")
        if len(bt):
            st.markdown("#### ✅ How accurate was it here?")
            wape_l = (bt["sales"] - bt["lightgbm"]).abs().sum() / max(bt["sales"].sum(), 1) * 100
            wape_s = (bt["sales"] - bt["seasonal_naive"]).abs().sum() / max(bt["sales"].sum(), 1) * 100
            m1, m2 = st.columns(2)
            m1.metric("LightGBM error (WAPE)", f"{wape_l:.0f}%")
            m2.metric("Seasonal baseline", f"{wape_s:.0f}%", f"{wape_s - wape_l:+.0f} pts better",
                      delta_color="normal")

# ================================================================= MODELS TAB
with tab_models:
    st.markdown("## Model comparison (time-based backtest)")
    st.caption(f"{info['n_folds']} rolling cut-offs × {info['horizon_weeks']} weeks ahead. "
               "Each model only saw data before its cut-off. Lower is better.")
    allm = csv("metrics_all_series.csv").set_index("model")
    samp = csv("metrics_sample.csv").set_index("model")
    nice = {"lightgbm": "LightGBM (global)", "prophet": "Prophet", "seasonal_naive": "Seasonal naive (last year)",
            "moving_avg_4w": "Moving average 4 wks", "naive_last_week": "Naive (same as last week)"}
    cols = ["MAE", "RMSE", "MAPE_%", "WAPE_%", "Bias_%", "WAPE_%_vs_seasonal_naive"]
    fmt = {c: st.column_config.NumberColumn(format="%.2f") for c in cols}

    k1, k2, k3 = st.columns(3)
    k1.metric("LightGBM WAPE", f"{info['lightgbm_WAPE_%']:.1f}%")
    k2.metric("WAPE improvement vs seasonal baseline", f"{info['WAPE_improvement_vs_seasonal_naive_%']:.1f}%")
    k3.metric("MAPE improvement vs seasonal baseline", f"{info['MAPE_improvement_vs_seasonal_naive_%']:.1f}%")

    st.markdown(f"#### All 5 models on the same {info['prophet_sample_series']} sampled series")
    st.dataframe(samp[cols].rename(index=nice), width="stretch", column_config=fmt)
    st.markdown(f"#### Baselines vs LightGBM on all {info['n_series']:,} series")
    st.dataframe(allm[cols].rename(index=nice), width="stretch", column_config=fmt)

    a, b = st.columns(2)
    with a:
        bar = go.Figure(go.Bar(x=samp["WAPE_%"].values, y=[nice[m] for m in samp.index], orientation="h",
                               marker_color=[ACCENT if m == "lightgbm" else MUTED for m in samp.index],
                               text=[f"{v:.1f}%" for v in samp["WAPE_%"]], textposition="outside"))
        bar.update_layout(title="WAPE by model (lower is better)", height=320, margin=dict(l=10, r=40, t=40, b=10),
                          yaxis=dict(autorange="reversed"), xaxis=dict(range=[0, samp["WAPE_%"].max() * 1.2]),
                          plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(bar, width="stretch")
    with b:
        byh = csv("wape_by_horizon.csv")
        line = go.Figure()
        colors = {"lightgbm": ACCENT, "seasonal_naive": "#64748b", "moving_avg_4w": "#a8a29e", "naive_last_week": "#cbd5e1"}
        for m, col in colors.items():
            line.add_trace(go.Scatter(x=byh["horizon"], y=byh[m], name=nice[m], mode="lines+markers",
                                      line=dict(color=col, width=3 if m == "lightgbm" else 1.5)))
        line.update_layout(title="WAPE by weeks ahead", height=320, margin=dict(l=10, r=10, t=40, b=10),
                           xaxis=dict(title="Weeks ahead", dtick=1), yaxis_title="WAPE %", plot_bgcolor="rgba(0,0,0,0)",
                           legend=dict(orientation="h", y=-0.3))
        st.plotly_chart(line, width="stretch")

    cov = info.get("p10_p90_coverage_calibrated_%")
    if cov is not None:
        st.markdown(f"**Forecast range check:** on the latest test weeks, **{cov:.0f}%** of actual sales fell inside "
                    f"the P10–P90 range (target ≈ 80%). Before conformal calibration it was "
                    f"{info['p10_p90_coverage_raw_%']:.0f}%.")

    imp = csv("feature_importance.csv").head(12)
    fi = go.Figure(go.Bar(x=imp["gain_share_%"], y=[FEATURE_LABELS.get(f, f) for f in imp["feature"]],
                          orientation="h", marker_color=ACCENT))
    fi.update_layout(title="Top 12 features (share of total gain)", height=380, yaxis=dict(autorange="reversed"),
                     margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fi, width="stretch")

# ================================================================= STORE TAB
with tab_store:
    st.markdown(f"## Store overview · {store}")
    tot_f = q("SELECT week_start, SUM(p50) AS p50 FROM forecast WHERE store_id = ? GROUP BY 1 ORDER BY 1", store)
    tot_h = q("SELECT week_start, SUM(sales) AS sales FROM history WHERE store_id = ? GROUP BY 1 ORDER BY 1", store)
    g = go.Figure()
    g.add_trace(go.Scatter(x=tot_h["week_start"], y=tot_h["sales"], name="Actual", line=dict(color=INK)))
    g.add_trace(go.Scatter(x=tot_f["week_start"], y=tot_f["p50"], name="Forecast", line=dict(color=ACCENT, width=3)))
    g.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified",
                    yaxis_title="Units per week (all products)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(g, width="stretch")

    st.markdown("#### Biggest expected changes (next 4 weeks vs last 4 weeks)")
    movers = q("""
        WITH f AS (SELECT item_id, SUM(p50) AS next4 FROM forecast WHERE store_id = ? GROUP BY 1),
             h AS (SELECT item_id, SUM(sales) AS last4 FROM history
                   WHERE store_id = ? AND week_start > (SELECT MAX(week_start) - INTERVAL 28 DAY FROM history)
                   GROUP BY 1)
        SELECT f.item_id, h.last4, ROUND(f.next4, 1) AS next4,
               ROUND((f.next4 / NULLIF(h.last4, 0) - 1) * 100, 1) AS change_pct
        FROM f JOIN h USING (item_id) WHERE h.last4 >= 8
        ORDER BY ABS(change_pct) DESC LIMIT 15""", store, store)
    st.dataframe(movers, hide_index=True, width="stretch",
                 column_config={"change_pct": st.column_config.NumberColumn("change %", format="%+.1f%%")})

# ================================================================= ABOUT TAB
with tab_about:
    st.markdown(f"""
## How it works
1. **PySpark** turns the M5 daily file (one column per day) into clean weekly rows, joins prices and calendar,
   and removes weeks before an item was launched.
2. **PySpark window functions** build features: sales 4–52 weeks ago, rolling averages, holidays, SNAP days, price changes.
3. **Time-based backtest**: {info['n_folds']} cut-offs; each model trains only on the past and predicts the next
   {info['horizon_weeks']} weeks.
4. **Models**: naive, moving average, seasonal naive, Prophet (sample), and one global **LightGBM** (Tweedie loss)
   plus P10/P90 quantile models calibrated with conformal prediction.
5. **This app** reads the results with **DuckDB** and turns them into an order plan and advice.
   An optional **local LLM (Ollama)** writes a short summary – no API key, no cost.

**Data:** {info['first_week']} → {info['last_week']} · {info['n_weekly_rows']:,} weekly rows ·
categories: {info['categories']}
""")
