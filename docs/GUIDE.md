# Retail Demand Forecasting – The Full Guide

This guide explains the whole project in simple English.
Read it from top to bottom once. Then keep it open while you build.

Every step has three parts:

1. **What** we do.
2. **Why** we do it.
3. **How** the code does it (with a small example).

---

## Contents

0. [What you are building](#0-what-you-are-building)
1. [Technologies and why we use each one](#1-technologies-and-why-we-use-each-one)
2. [Do I need any paid API keys?](#2-do-i-need-any-paid-api-keys)
3. [Project folders](#3-project-folders)
4. [Setup (Colab, laptop, Windows)](#4-setup)
5. [Get the data](#5-get-the-data)
6. [Step 1 – PySpark data preparation](#6-step-1--pyspark-data-preparation)
7. [Step 2 – Feature engineering](#7-step-2--feature-engineering)
8. [Step 3 – The models](#8-step-3--the-models)
9. [Step 4 – Time-based validation](#9-step-4--time-based-validation)
10. [Step 5 – Metrics: MAE, RMSE, MAPE, WAPE, Bias](#10-step-5--metrics)
11. [Step 6 – Forecast range and conformal calibration](#11-step-6--forecast-range-p10p90)
12. [Step 7 – Business advice (rules + local LLM)](#12-step-7--business-advice)
13. [Step 8 – The Streamlit dashboard](#13-step-8--the-streamlit-dashboard)
14. [MLflow experiment tracking](#14-mlflow-experiment-tracking)
15. [Tests, CI and Docker](#15-tests-ci-and-docker)
16. [Results and how to report them honestly](#16-results-and-the-cv-line)
17. [Two-week plan](#17-two-week-plan)
18. [Interview questions and answers](#18-interview-questions-and-answers)
19. [Troubleshooting](#19-troubleshooting)
20. [Ideas to go further](#20-ideas-to-go-further)

---

## 0. What you are building

A store must decide **how much stock to order** for every product.

- Order too little → empty shelves → lost sales and angry customers.
- Order too much → money stuck in stock → for food, it spoils and is thrown away.

So the business question is simple:

> "How many units of this product will this store sell in each of the next 4 weeks?"

Our system answers it for **every product in every store**, and then says what to do.

The finished system has 5 parts:

```
M5 CSV files ─► PySpark (clean + features) ─► Models + backtest ─► Forecast files ─► Streamlit app
```

Example of the final result for one product:

| Week | Event | Expected (P50) | High (P90) | Suggested order |
|---|---|---|---|---|
| 21 May 2016 | | 66 | 80 | 80 |
| 28 May 2016 | Memorial Day | 76 | 84 | 84 |
| 04 Jun 2016 | | 80 | 90 | 91 |
| 11 Jun 2016 | | 68 | 77 | 77 |

And advice like:

> "Order about 21% more stock before the Memorial Day week (starts 28 May 2016)."

**Why weekly and not daily?**
A food distributor like Sysco plans deliveries and orders **by week**.
Weekly data is also less noisy and 7× smaller, so it runs on free Colab.
(The trade-off: "day of week" stops being a feature, because one row = one whole week.
The weekly pattern is already inside the weekly total.)

**Why the FOODS category by default?**
Sysco is a food distribution company. Forecasting food demand matches their business.
Food also has extra signals: SNAP (food-stamp) days and holiday cooking.
You can switch to all categories in `configs/config.yaml` (`categories: []`).

---

## 1. Technologies and why we use each one

| Technology | What it is | Why we use it here | Free? |
|---|---|---|---|
| **Python 3.10+** | Programming language | Standard for data science | ✅ |
| **PySpark** | Python API for Apache Spark, a distributed data engine | The M5 sales file becomes ~59 million rows after unpivoting. Spark processes it in parallel chunks. Same code runs on a Databricks cluster. Sysco asks for it. | ✅ |
| **Spark window functions** | "Look at previous rows of the same series" in SQL style | Build lag and rolling features for thousands of series at once, without loops | ✅ |
| **Parquet** | Column-based file format | 5–10× smaller than CSV, keeps data types, very fast to read | ✅ |
| **pandas / NumPy** | In-memory tables and maths | Model training after Spark has shrunk the data | ✅ |
| **LightGBM** | Gradient-boosted decision trees (Microsoft) | Fast, accurate, handles missing values and categories. Top M5 solutions used it. | ✅ |
| **Tweedie loss** | A loss function for counts with many zeros | Sales are never negative and often zero. Tweedie fits that shape. | ✅ |
| **Quantile regression** | Predicts the 10% and 90% values, not only the middle | Gives a forecast range → safety stock | ✅ |
| **Conformal prediction** | A modern method to calibrate ranges using past errors | Makes the P10–P90 range actually hold ~80% of real values | ✅ |
| **Prophet** | Statistical model from Meta: trend + seasonality + holidays | Classic, explainable comparison model | ✅ |
| **MLflow** | Experiment tracking | Saves each run's settings, scores and model file. Industry standard. Runs locally with SQLite. | ✅ |
| **Streamlit** | Python → web app | Build the dashboard in pure Python | ✅ |
| **DuckDB** | In-process SQL database | Runs SQL directly on Parquet files. Fast filters in the app, no server | ✅ |
| **Plotly** | Interactive charts | Zoom, hover, range slider | ✅ |
| **Ollama** | Runs open LLMs (Llama 3.2, Qwen, …) on your own computer | Writes a short manager summary. **No API key, no cost, no internet** | ✅ |
| **pytest** | Testing | Includes a test that proves there is no data leakage | ✅ |
| **Ruff** | Very fast Python linter | Clean, consistent code | ✅ |
| **GitHub Actions** | Free CI on GitHub | Runs tests + a full mini pipeline on every push | ✅ |
| **Docker** | Container | Anyone can run the dashboard with one command | ✅ |
| **uv** (optional) | Very fast Python package installer | Modern replacement for pip/venv | ✅ |

**Why these are "trending" and valued by employers:**
global LightGBM models, conformal prediction, MLflow, DuckDB, Streamlit, and local LLMs are
all widely used in 2025–2026 data-science teams. PySpark is the standard for big data.

---

## 2. Do I need any paid API keys?

**No.** Everything is free.

| Thing | Key needed? | What to do |
|---|---|---|
| Kaggle data download | A free Kaggle token (`kaggle.json`) | Kaggle → Settings → API → Create New Token. Or download the zip by hand in the browser. |
| LLM summary | **No key.** It runs locally | Install Ollama, `ollama pull llama3.2:3b`. If Ollama is not running, the app uses rule-based advice. |
| MLflow | No | It writes to a local file `mlflow.db` |
| Streamlit | No | Runs on your laptop. Optional free hosting on Streamlit Community Cloud |
| Colab | Free Google account | |

---

## 3. Project folders

```
demand-forecasting/
├── configs/config.yaml          ← ALL settings live here
├── data/
│   ├── raw/                     ← put the 3 M5 CSV files here
│   ├── processed/               ← Spark output (Parquet)
│   └── outputs/                 ← forecasts, metrics, models (the app reads these)
├── src/forecasting/
│   ├── config.py                ← reads config.yaml, blocks leaky settings
│   ├── spark_session.py         ← creates Spark (local or Databricks)
│   ├── prep.py                  ← STEP 1: PySpark cleaning + weekly aggregation
│   ├── features.py              ← STEP 2: PySpark lag / rolling / calendar / price features
│   ├── validation.py            ← time-based folds
│   ├── models/
│   │   ├── baselines.py         ← naive, moving average, seasonal naive
│   │   ├── prophet_model.py     ← Prophet
│   │   └── lgbm_model.py        ← LightGBM (Tweedie + quantiles)
│   ├── metrics.py               ← MAE, RMSE, MAPE, WAPE, Bias + comparison table
│   ├── train.py                 ← backtest, final model, forecast, explanations, MLflow
│   ├── advice.py                ← business rules + order plan
│   ├── llm.py                   ← optional local LLM (Ollama)
│   └── pipeline.py              ← command line: --stage prep|features|spark|train|all
├── app/streamlit_app.py         ← the dashboard
├── scripts/
│   ├── make_sample_data.py      ← fake data in M5 format, for testing
│   └── download_m5.sh           ← real data from Kaggle
├── notebooks/run_on_colab.ipynb ← run everything on free Colab
├── tests/                       ← unit tests + leakage test
├── Dockerfile, Makefile, .github/workflows/ci.yml
└── docs/GUIDE.md                ← this file
```

**Why this structure?**
Code lives in a Python package (`src/forecasting`), not in one giant notebook.
This is what real teams do. It is easy to test, reuse and review.
The notebook only *calls* the package.

---

## 4. Setup

### Option A – Google Colab (recommended for the heavy Spark + training part)

1. Push this project to your GitHub (see section 15).
2. Open `notebooks/run_on_colab.ipynb` in Colab (File → Open notebook → GitHub).
3. Run the cells from top to bottom.

Colab already has Java and PySpark. Free Colab has about 12 GB RAM, which is enough for FOODS.

### Option B – Your laptop (Linux / macOS / Windows with WSL)

You need **Java 17 or newer** for Spark. Check with `java -version`.

```bash
# with uv (fast)
pip install uv
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install -e .

# or with normal pip
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

`pip install -e .` installs our `forecasting` package in "editable" mode.
Now `python -m forecasting.pipeline` works from anywhere, and code changes apply immediately.

### Windows note

Spark on plain Windows needs extra files (`winutils.exe`) and often fails.
Easiest path:

- Run the **pipeline** on Colab.
- Download `data/outputs` (last notebook cell).
- Run only the **dashboard** on Windows: `pip install streamlit plotly duckdb pandas pyarrow pyyaml` then `streamlit run app/streamlit_app.py`.

Or install WSL (Ubuntu inside Windows) and follow Option B.

### Databricks Free Edition

Databricks' free offer (it replaced the old Community Edition) runs the same PySpark code.
`spark_session.py` detects Databricks and reuses its session.
Upload the CSVs to a Volume, set `raw_dir` in the config to that path, and run `prep.py` / `features.py` there.

---

## 5. Get the data

### The M5 dataset in one minute

M5 is a famous Kaggle competition (2020) with real Walmart data:

- 3,049 products × 10 stores = **30,490 item-store series**
- 3 states (California, Texas, Wisconsin), 3 categories (FOODS, HOUSEHOLD, HOBBIES)
- 1,941 days (29 Jan 2011 → 22 May 2016)

Three files:

| File | Shape | Example |
|---|---|---|
| `sales_train_evaluation.csv` | 30,490 rows × 1,947 columns. **One column per day** | `FOODS_3_090_CA_3_evaluation, …, d_1=108, d_2=132, …` |
| `calendar.csv` | One row per day | `2016-05-28, wm_yr_wk=11618, event_name_1=…, snap_CA=0` |
| `sell_prices.csv` | One row per store-item-week | `CA_1, FOODS_3_090, 11618, 1.25` |

### Download

```bash
bash scripts/download_m5.sh        # needs ~/.kaggle/kaggle.json and accepted rules
```

Or download the zip from the competition's Data tab and unzip the CSVs into `data/raw/`.

### Test first with fake data (2 minutes)

```bash
python scripts/make_sample_data.py --items-per-dept 8
```

This writes 3 files in **exactly the M5 format**, with realistic patterns
(seasons, holidays, SNAP days, price promotions, new item launches, Christmas closures).
Use it to check that everything runs. **Never report fake-data results.**

### Run everything

```bash
python -m forecasting.pipeline --stage all
```

or stage by stage: `--stage prep`, `--stage features`, `--stage train`.

---

## 6. Step 1 – PySpark data preparation

File: `src/forecasting/prep.py`

### 6.1 Start Spark

```python
SparkSession.builder.master("local[*]").config("spark.driver.memory", "8g")...
```

- `local[*]` = run on this one machine and use **all CPU cores**.
- `driver.memory` = how much RAM Spark may use.
- `shuffle.partitions = 64` = how many pieces to split data into when grouping.
  The default (200) is too many for one machine and makes small jobs slow.

### 6.2 Read the files

```python
sales = spark.read.csv(".../sales_train_evaluation.csv", header=True, inferSchema=False)
```

**Why `inferSchema=False`?** With 1,947 columns, Spark would read the whole file twice to guess types.
We read everything as text and convert only the sales column later. Much faster.

### 6.3 Keep only what we need

```python
sales = sales.filter(F.col("cat_id").isin(["FOODS"]))
```

Filtering **before** the heavy work makes everything after it faster.

### 6.4 Wide → long (unpivot)

The file has one column per day. Models need **one row per item per day**.

Before:

| id | d_1 | d_2 | d_3 |
|---|---|---|---|
| FOODS_1_001_CA_1 | 3 | 0 | 2 |

After:

| id | d | sales |
|---|---|---|
| FOODS_1_001_CA_1 | d_1 | 3 |
| FOODS_1_001_CA_1 | d_2 | 0 |
| FOODS_1_001_CA_1 | d_3 | 2 |

```python
long = sales.unpivot(ID_COLS, day_cols, "d", "sales")
```

`unpivot` is the modern Spark (3.4+) way. For FOODS this creates ~28 million rows;
for all categories ~59 million. This is exactly where Spark beats pandas.

### 6.5 Join the calendar

`d_1` means nothing alone. The calendar turns it into a real date, a Walmart week number,
holiday names and SNAP flags.

```python
daily = sales_long.join(F.broadcast(cal), on="d")
```

**`broadcast`**: the calendar is tiny (1,969 rows). Spark sends a copy to every worker
instead of shuffling 28 million rows across the network. This is a classic Spark speed trick.

**SNAP days**: the US food-stamp programme pays on certain days of the month, different per state.
Food sales jump on those days. We pick the right state's flag per row:

```python
snap = F.when(state == "CA", snap_CA).when(state == "TX", snap_TX)...
```

### 6.6 Daily → weekly

```python
weekly = daily.groupBy(id_cols, "wm_yr_wk").agg(
    F.sum("sales"), F.min("date").alias("week_start"), F.count("*").alias("n_days"),
    F.sum("snap").alias("snap_days"), F.sum("is_event").alias("event_days"))
weekly = weekly.filter("n_days = 7")
```

**Why drop weeks with fewer than 7 days?** The last week in the file has only 2 days.
Its total would look like a sudden crash in sales, and the model would learn a fake drop.

### 6.7 Join prices and remove pre-launch weeks

In M5 an item has **no price** in a store until it is launched there.
Before launch, sales are 0 because the item was **not on the shelf** – not because nobody wanted it.

If we keep those zeros, the model learns "this item sells 0" for years. That is wrong.
So for each series we find the first week with a price and drop everything before it:

```python
first_price_week = F.min(F.when(sell_price.isNotNull(), week_start)).over(Window.partitionBy("id"))
```

Rare missing prices after launch are filled with the last known price (forward fill):

```python
F.last("sell_price", ignorenulls=True).over(window_from_start_to_current_row)
```

### 6.8 Write Parquet

```python
weekly.repartition("store_id").write.parquet("data/processed/weekly_sales.parquet")
```

We also write `calendar_weekly.parquet`. The M5 calendar runs **28 days past** the sales data,
so it tells us which **future** weeks have holidays. We need that for forecasting.

---

## 7. Step 2 – Feature engineering

File: `src/forecasting/features.py`

A model cannot "see" a time series. It only sees **one row of numbers** at a time.
Features put the history into that row.

### 7.1 The leakage rule (the most important idea in this project)

**Data leakage** = the model uses information it would not have in real life.
It gives great test scores and terrible real results.

We forecast up to **4 weeks ahead**.
Imagine today is the cut-off week **T**. The newest sales we know are for week T.

- To forecast week **T+1**, sales from week T are "1 week ago" → allowed.
- To forecast week **T+4**, sales from week T are "4 weeks ago". Sales from week T+1 are "3 weeks ago" – but we **do not know them yet**!

So if one model must forecast all 4 weeks, the smallest safe lag is **4 weeks**.
That is why `min_lag: 4` and every lag ≥ 4.
`config.py` refuses to run if you set a smaller lag. A test also checks this.

This is called the **direct strategy with a minimum lag**. It was used by top M5 solutions
("lag ≥ 28 days" there, because they forecast 28 days).

### 7.2 Lag features – "sales N weeks ago"

```python
w = Window.partitionBy("id").orderBy("week_idx")
df = df.withColumn("lag_4", F.lag("sales", 4).over(w))
```

- `partitionBy("id")`: look only inside the same item-store series.
- `orderBy("week_idx")`: in time order.
- `F.lag("sales", 4)`: take the value 4 rows earlier.

Example for one series:

| week | sales | lag_4 | lag_52 |
|---|---|---|---|
| 60 | 60 | 56 | 8 |
| 61 | 61 | 57 | 9 |

We use lags 4, 5, 6, 8, 12, 26 and **52** (same week last year → yearly pattern).

### 7.3 Rolling features – averages over a window

```python
frame = w.rowsBetween(-(4 + 4 - 1), -4)   # weeks t-7 .. t-4
df = df.withColumn("roll_mean_4", F.avg("sales").over(frame))
```

The window **ends 4 weeks back**, again because of the leakage rule.
We use windows of 4, 8, 13 (≈ 3 months), 26 and 52 weeks.
We also compute standard deviation ("how bumpy"), maximum ("peak week") and:

- `zero_share_13` – share of weeks with zero sales. Tells the model the item sells irregularly.
- `trend_4_26` – recent level ÷ 6-month level. Above 1 = growing.

### 7.4 Calendar features

| Feature | Meaning |
|---|---|
| `week_of_year`, `month`, `year` | Time of year, long-term changes |
| `event_days`, `has_event` | Holidays in this week (Thanksgiving, Christmas, Super Bowl, …) |
| `event_next_week`, `event_prev_week` | People shop **before** holidays and less right after |
| `snap_days` | Number of SNAP days in the week (food-stamp effect) |

Holidays are **planned in advance**, so using next week's holiday is not leakage.

### 7.5 Price features

| Feature | Meaning |
|---|---|
| `sell_price` | Current price |
| `price_change_1w` | % change vs last week → catches promotions |
| `price_rel_52w` | Price ÷ its own 1-year average. 0.8 = on sale (20% cheaper than usual) |

Prices are set by the retailer in advance, so they are known for future weeks.
(For the future weeks we carry forward the last known price.)

### 7.6 Series information

`store_id`, `state_id`, `dept_id`, `item_id`, and `weeks_since_launch` (new items behave differently).

LightGBM treats the IDs as **categorical** – it learns "this store sells more", "this item is a best-seller".

### 7.7 Future rows

For every series we add **4 empty future weeks** (sales unknown) before computing features.
Then the final forecast uses **exactly the same feature code** as training.
This avoids a very common bug: training features and forecasting features that do not match.

In total there are **36 features**.

---

## 8. Step 3 – The models

We always build from simple to complex. A complex model is only worth it if it **clearly beats** simple ones.

### 8.1 Baselines (`models/baselines.py`)

| Baseline | Rule | Example (forecast for next week) |
|---|---|---|
| **Naive** | "Same as last week" | Last week = 50 → forecast 50 |
| **Moving average 4w** | Average of last 4 weeks | 50, 40, 60, 50 → 50 |
| **Seasonal naive** | "Same week last year" | Same week last year = 70 → 70 |

Seasonal naive is our **main reference**. The project goal is to beat it.

### 8.2 Prophet (`models/prophet_model.py`)

Prophet splits a series into **trend + yearly seasonality + holiday effect**:

```
sales(t) = trend(t) + yearly_pattern(t) + β × event_days(t) + noise
```

Settings we chose and why:

- `yearly_seasonality=True` only if the series has ≥ 2 years (otherwise it cannot learn a yearly shape).
- `weekly_seasonality=False` – our data is already weekly; there is no day-of-week pattern inside it.
- `add_regressor("event_days")` – holidays.
- `uncertainty_samples=0` – skip the slow sampling step.

**Limit:** Prophet fits **one model per series**. 14,000 series × 3 folds = 42,000 fits → hours.
So we run Prophet on a **random sample of 100 series**, and compare all models on that same sample.
This is fair and honest, and we say it clearly.

### 8.3 LightGBM – one global model (`models/lgbm_model.py`)

**Global model** = one model trained on **all** series together.
It learns patterns that repeat across thousands of items: holiday lift, price effects, SNAP effect, seasonality.
A new or small item benefits from what the model learned on other items.

**How gradient boosting works (simple version):**
1. Start with a simple guess.
2. Build a small decision tree that predicts the **mistakes** of the current guess.
3. Add it (a little) to the guess.
4. Repeat hundreds of times.

**Tweedie objective:** sales are counts ≥ 0 and often 0. Normal squared error assumes a bell curve
and can even predict negative sales. Tweedie is designed for "lots of zeros + a long right tail".

**Key settings** (`configs/config.yaml`):

| Setting | Value | Meaning |
|---|---|---|
| `learning_rate` | 0.05 | How big each correction step is. Smaller = slower but safer |
| `num_leaves` | 127 | How complex each tree can be |
| `min_data_in_leaf` | 100 | Each leaf needs ≥ 100 rows → avoids learning noise |
| `feature_fraction` | 0.8 | Each tree sees 80% of features → less overfitting |
| `bagging_fraction` | 0.8 | Each tree sees 80% of rows |
| `early_stopping_rounds` | 100 | Stop adding trees when validation stops improving |

**Early stopping without leakage:** inside each training window we hold out the **last 4 weeks**
(time-based, never random) to decide how many trees to use.
The final model uses the average best number of trees from the backtest.

### 8.4 Explaining each forecast

```python
contrib = model.predict(X, pred_contrib=True)
```

LightGBM can split every prediction into "how much each feature pushed it up or down"
(the same idea as SHAP values, built in, no extra package).
The app turns the top 5 into sentences like "↑ holiday next week pushes the forecast up".

---

## 9. Step 4 – Time-based validation

File: `src/forecasting/validation.py`

### Why never split randomly?

With a random split, the model might train on **June** and be tested on **May**.
It "knows the future", so the score looks great but is fake.
In real life you always forecast weeks you have never seen.

### Rolling-origin backtest

We pretend to stand at a past cut-off date, train on everything before it, and forecast the next 4 weeks.
We do this 3 times, 4 weeks apart:

```
fold 1: |=========== train ===========|test|
fold 2: |=============== train ===========|test|
fold 3: |=================== train ===========|test|   ← most recent 4 weeks
```

```python
cutoff = last_week - horizon - i * step
train  = week_idx <= cutoff
test   = cutoff < week_idx <= cutoff + 4
```

**Why 3 folds and not 1?** One test month might be unusual (for example a holiday month).
Three folds give a more reliable average.

Every model (baselines, Prophet, LightGBM) is tested on **exactly the same weeks**.

We also report error **by weeks ahead** (1, 2, 3, 4). Usually error grows a little with distance.

---

## 10. Step 5 – Metrics

File: `src/forecasting/metrics.py`. Lower is better for all.

Example: actual = [10, 0, 5], forecast = [8, 1, 5]. Errors = [2, 1, 0].

| Metric | Formula | Example | Meaning |
|---|---|---|---|
| **MAE** | average of \|error\| | (2+1+0)/3 = **1.0** | "On average we miss by 1 unit" |
| **RMSE** | √ average of error² | √((4+1+0)/3) = **1.29** | Punishes big misses more |
| **MAPE** | average of \|error\| / actual, **only where actual > 0** | (2/10 + 0/5)/2 = **10%** | "On average we miss by 10%" |
| **WAPE** | Σ\|error\| / Σactual | 3/15 = **20%** | Retail favourite |
| **Bias** | Σ(forecast − actual) / Σactual | (−2+1+0)/15 = **−6.7%** | Negative = we under-forecast |

### Why MAPE is tricky (say this in interviews!)

- MAPE divides by the actual value. When actual = 0, it is impossible (÷ 0). We skip those weeks.
- When actual = 1 and forecast = 3, MAPE = 200% for a tiny 2-unit miss. Slow items dominate the score.

**WAPE** solves both: no division by zero, and big sellers count more – which is what matters for money.
We report all of them, and you can explain why WAPE is the main metric.

The comparison table also shows "**% better than seasonal naive**" for each metric:

```
improvement = (1 − model_error / seasonal_naive_error) × 100
```

---

## 11. Step 6 – Forecast range (P10–P90)

A single number is not enough for ordering. A manager needs to know the **risk**.

- **P50** = middle forecast (half the time actual is above, half below).
- **P10** = low case (only 10% chance actual is lower).
- **P90** = high case (only 10% chance actual is higher).

We train 2 extra LightGBM models with the **quantile** objective (α = 0.1 and α = 0.9).

### Conformal calibration (modern technique)

Raw quantile models are usually **too confident** (the range is too narrow).
On the sample data, only 55% of actual values fell inside P10–P90 (target: 80%).

**Conformal prediction** fixes this using past mistakes:

1. On backtest fold 2, measure how far actual values fall **outside** the range
   (scaled by each item's normal sales level).
2. Find how much we must widen the range so 80% of actuals fall inside.
3. Apply that widening to fold 3 → measured coverage rose to **76%** (sample data).
4. Apply the same widening to the final forecast.

```python
score = max(lo - y, y - hi) / scale
qhat  = quantile(score, 0.8)
new_lo, new_hi = lo - qhat*scale, hi + qhat*scale
```

### Safety stock

```
safety stock     = P90 − P50
suggested order  = P50 + safety stock = P90   (rounded up)
```

Meaning: "order enough to cover demand in about 9 weeks out of 10."

---

## 12. Step 7 – Business advice

File: `src/forecasting/advice.py`

### Rule-based advice (always works, fully explainable)

| Rule | Example output |
|---|---|
| Holiday week forecast ≥ 10% above normal weeks | "Order about 21% more stock before the Memorial Day week (starts 28 May 2016)." |
| Next 4 weeks ≥ 15% above last 4 weeks | "Demand is rising … Increase regular orders." |
| Next 4 weeks ≥ 15% below | "Demand is falling … Reduce orders – for food this avoids spoilage." |
| ≥ 40% of recent weeks had zero sales | "This item sells irregularly … Keep a small buffer." |
| Very wide P10–P90 range | "High uncertainty. Review this item every week." |
| Always | "Suggested total order for 4 weeks: 332 units (expected 290 + safety stock 40)." |

### Local LLM summary (optional, free)

File: `src/forecasting/llm.py`

1. Install Ollama: https://ollama.com (Windows, macOS, Linux).
2. `ollama pull llama3.2:3b` (about 2 GB; `qwen2.5:3b` also works). Change `llm.model` in the config if you pick another.
3. Ollama runs a local server at `http://localhost:11434`. The app calls it with plain HTTP.

We send **only the facts** (numbers + rule-based advice) as JSON, and the system prompt says:
*"Use ONLY the numbers in the facts. Never invent numbers."*
Temperature is 0.2 (more factual, less creative).

**Why rules first, LLM second?** The numbers and decisions come from the model and clear rules,
which you can test and explain. The LLM only rewrites them in friendly language.
If Ollama is not running, nothing breaks – the app shows the rule-based advice.
This "LLM on top of a reliable system" design is how companies use LLMs safely.

---

## 13. Step 8 – The Streamlit dashboard

File: `app/streamlit_app.py`. Run: `streamlit run app/streamlit_app.py`

### Tabs

1. **🔮 Forecast**
   - Sidebar: choose **Store → Department → Product** (best sellers listed first).
   - 4 KPI cards: expected units, suggested order, change vs last year, current price.
   - Chart: actual sales, past test forecasts (dotted orange), next 4 weeks (green line) with the P10–P90 band, holiday weeks as dotted lines, range slider for older history.
   - Business advice + optional AI summary.
   - Weekly order plan table + **CSV download**.
   - "Why this forecast?" (top drivers) and "How accurate was it here?" (this item's backtest error vs baseline).
2. **📊 Model comparison** – the metrics tables, WAPE bar chart, error by weeks ahead, range coverage, top features.
3. **🏬 Store overview** – total store forecast and the 15 items with the biggest expected change.
4. **ℹ️ How it works** – short method summary.

### Technical choices

- **DuckDB** runs SQL straight on the Parquet files:
  `SELECT * FROM forecast WHERE id = ?` – only one product's rows are read. Fast even for millions of rows.
- `@st.cache_data` / `@st.cache_resource` – results are cached, so switching products is instant.
- **Plotly** – interactive charts (hover, zoom).
- `.streamlit/config.toml` – custom colour theme.

### Free deployment

Streamlit Community Cloud (share.streamlit.io) deploys from a public GitHub repo for free.
The outputs for FOODS are small enough to commit (or commit outputs for a few stores only).
You can also use Docker (section 15).

---

## 14. MLflow experiment tracking

Every training run is recorded: settings, metrics (MAE/RMSE/MAPE/WAPE per model), coverage, and files.

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
# open http://localhost:5000
```

Why: when you try a new idea (another learning rate, more features), you can compare runs side by side
instead of losing track in notebook cells. This is standard MLOps practice.

---

## 15. Tests, CI and Docker

### Tests

```bash
pytest -q
```

| Test | What it proves |
|---|---|
| `test_metrics_basic` | Metric formulas are correct (and MAPE skips zero weeks) |
| `test_folds_are_in_the_past…` | Folds are ordered in time and the last one ends at the last week |
| `test_config_rejects_leaky_lags` | You cannot set a lag smaller than the horizon |
| `test_baselines` | Naive / moving average / seasonal naive give the right numbers |
| `test_advice_flags_holiday…` | Holiday rule and order plan work |
| **`test_lags_and_rolling_only_look_back`** | Runs the real Spark feature code and proves no feature uses the last 3 weeks → **no leakage** |

### GitHub Actions (`.github/workflows/ci.yml`)

On every push: install → Ruff lint → pytest → create tiny fake data → **run the full pipeline end to end**.
A green ✔ on your repo shows recruiters the project actually works.

### Docker

```bash
docker build -t demand-forecasting .
docker run -p 8501:8501 demand-forecasting
```

### Push to GitHub

```bash
git init && git add . && git commit -m "Retail demand forecasting: PySpark + LightGBM + Streamlit"
git branch -M main
git remote add origin https://github.com/kaveeshaDivyanjalee/demand-forecasting.git
git push -u origin main
```

`.gitignore` already excludes the big data files.

---

## 16. Results and the CV line

### Sample-data run (fake data, only to show the pipeline works)

240 series, 3 folds × 4 weeks, Prophet on 100 sampled series:

| Model | MAE | RMSE | MAPE % | WAPE % |
|---|---|---|---|---|
| **LightGBM** | **3.9** | **6.2** | **23.5** | **16.2** |
| Prophet | 4.8 | 7.5 | 25.2 | 20.1 |
| Moving average 4w | 4.9 | 8.0 | 28.6 | 20.4 |
| Seasonal naive | 6.3 | 9.6 | 34.2 | 26.0 |
| Naive (last week) | 6.4 | 10.4 | 35.9 | 26.4 |

**These numbers are from simulated data. Do not put them on your CV.**

### On the real M5 data

Run the pipeline on the real files. Then open `data/outputs/run_info.json`. It contains:

- `n_weekly_rows` and `n_series`
- `lightgbm_WAPE_%`, `lightgbm_MAPE_%`
- `WAPE_improvement_vs_seasonal_naive_%`, `MAPE_improvement_vs_seasonal_naive_%`
- `p10_p90_coverage_calibrated_%`

Real retail data is harder than the fake data, so expect smaller improvements.
That is normal. An honest smaller number is much better than a big number you cannot defend.

### CV line (fill in YOUR real numbers)

> Built a retail demand forecasting system on **[28M]** daily sales records (M5/Walmart, FOODS category) using
> PySpark and a global LightGBM model; reduced WAPE by **[X]%** (MAPE by **[Y]%**) versus a seasonal-naive baseline
> under rolling-origin time-based validation, with conformal P10–P90 intervals and a Streamlit dashboard that converts forecasts into weekly order plans.

How to get the record count: FOODS has 14,370 series × 1,941 days ≈ **27.9M** daily records.
If you switch to all categories: 30,490 × 1,941 ≈ **59.2M**.
Use the number that matches the data you actually processed.

---

## 17. Two-week plan

| Day | Task | Done when |
|---|---|---|
| 1 | Read this guide. Set up Colab + GitHub repo. Run on fake data. | App opens with fake data |
| 2 | Download real M5. Explore it in a notebook (plot a few items, zeros, holidays). | You can explain the 3 files |
| 3 | Run and study `prep.py`. Check row counts at each step. | `weekly_sales.parquet` exists |
| 4 | Study `features.py`. Print features for one item and check lags by hand. | You can explain the leakage rule |
| 5 | Baselines + metrics. Read `metrics.py`. | Baseline table |
| 6 | Prophet on the sample. | Prophet row in the table |
| 7 | LightGBM backtest. | Full comparison table |
| 8 | Tuning: try 2–3 settings, compare in MLflow. | Best run chosen |
| 9 | Quantiles + conformal check. | Coverage close to 80% |
| 10 | Dashboard on real outputs. | All 4 tabs work |
| 11 | Ollama summary + advice review. | Advice reads well |
| 12 | Tests, CI green, Docker. | ✔ on GitHub |
| 13 | README results table, screenshots, deploy to Streamlit Cloud. | Public link |
| 14 | Practise the interview answers below. | You can explain it in 2 minutes |

---

## 18. Interview questions and answers

Short sentences. Easy to say slowly.

**Q: Explain your project in 30 seconds.**
I forecast weekly product sales for Walmart stores. I used the M5 dataset. It has about 59 million daily sales rows.
I cleaned and aggregated it with PySpark. I built lag, rolling, holiday and price features.
I compared simple baselines, Prophet and LightGBM. I used time-based validation only.
LightGBM beat the seasonal baseline by [X]% in WAPE.
A Streamlit dashboard turns the forecast into a weekly order plan.

**Q: Why PySpark?**
After unpivoting, the data has tens of millions of rows. Spark processes it in parallel.
And the same code runs on a Databricks cluster without changes.

**Q: How did you avoid data leakage?**
I forecast 4 weeks ahead. So every lag and rolling window ends at least 4 weeks back.
I have a unit test that checks this on the real Spark code.
I also never split randomly. I used rolling time-based folds.

**Q: Why WAPE and not only MAPE?**
Many weeks have zero sales. MAPE cannot divide by zero.
And MAPE gives too much weight to slow items. WAPE weights by volume, which matches money.

**Q: Why one global LightGBM model and not one model per item?**
One model learns from all items together. Holiday and price effects are shared.
Small and new items benefit. It is also much faster to train and maintain.

**Q: Why Tweedie?**
Sales are counts. They are never negative and often zero. Tweedie is made for that shape.

**Q: How does your forecast help the business?**
It gives a likely range, not one number. The P90 value sets the safety stock.
So the store orders enough in about 9 weeks out of 10, without too much waste.
For food, less waste matters a lot.

**Q: Why did you add an LLM?**
Only to write a short, friendly summary. The numbers come from the model and fixed rules.
The LLM runs locally with Ollama. No API key and no data leaves the computer.

**Q: What would you improve?**
Daily forecasts, horizon-specific models, hierarchical reconciliation across stores,
and testing a deep learning model like N-BEATS or a time-series foundation model.

---

## 19. Troubleshooting

| Problem | Fix |
|---|---|
| `JAVA_HOME is not set` / Java errors | Install Java 17+ (`sudo apt install openjdk-17-jdk`), or use Colab |
| Spark `OutOfMemoryError` | Lower data: `stores: ["CA_1","CA_2"]` or keep `categories: ["FOODS"]`; or set `driver_memory: 4g` on small laptops |
| Colab session crashes during training | Restart runtime, run `--stage train` only (Spark output is saved) |
| `unpivot` not found | You have Spark < 3.4. `pip install -U pyspark` |
| Prophet is very slow | Lower `prophet_sample_series` to 30 |
| App says "No results yet" | Run the pipeline first; check `data/outputs/forecast.parquet` exists |
| AI summary not shown | Start Ollama (`ollama serve`) and check `ollama list` shows your model |
| MLflow error about file store | Keep `tracking_uri: sqlite:///mlflow.db` (newer MLflow prefers a database) |
| Kaggle 403 error | Accept the competition rules in the browser first |

---

## 20. Ideas to go further

1. **Horizon-specific models** – one model per weeks-ahead (1, 2, 3, 4). Week 1 can then use lag 1.
2. **Daily forecasting** – closer to the original M5 task; day-of-week becomes a feature.
3. **Hierarchical reconciliation** – make item forecasts add up to store and state totals.
4. **Hyperparameter search with Optuna** (free) logged into MLflow.
5. **Deep learning / foundation models** – N-BEATS, TFT, or a pretrained time-series model such as Chronos, compared against LightGBM.
6. **Price simulation** in the app – "What if we cut the price by 10%?"
7. **Orchestration** – schedule the pipeline weekly with Prefect or Airflow.
