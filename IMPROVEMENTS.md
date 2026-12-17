# Model Improvement Plan

Action plan for improving the accuracy and efficiency of the traffic congestion predictor.

Every number marked ✅ was measured directly against `processed_data_2023.csv` and the saved
`.joblib` models, not estimated. Timestamps are Singapore local time (`+08:00`), which is how the
training scripts parse them.

---

## 0. Where we actually stand

### Dataset facts ✅

| Property | Value |
|---|---|
| Rows | 746,917 |
| Cameras | 90 |
| Date range | 2022-12-31 → 2023-12-30 |
| **Median sampling interval** | **60.03 minutes** (hourly, not real-time) |
| **Prediction horizon** | **1 hour ahead** (target = `congestion_label.shift(-1)`) |
| Class balance | 39.9% Free Flow / 19.4% Moderate / 40.8% Congested |
| `vehicle_count` | mean 6.03, median 4, p75 9, max 47 |

Two consequences the README never states: the lag features look back **hours**, not minutes; and
the majority class is **Congested**, not Free Flow.

### The shipped model vs simple baselines ✅

Measured on the held-out week that the README's own training protocol defines (train on the first
90 days, test on the next 7; n = 14,637):

| Predictor | Accuracy | Macro-F1 |
|---|---|---|
| Shipped `tuned_traffic_model.joblib` | **0.694** | **0.646** |
| Persistence, 1-step — `next label = current label` | 0.658 | 0.599 |
| Persistence, 2-step — `next label = previous label` | 0.617 | 0.560 |
| Majority class | 0.413 | — |

The model **does beat** the naive baselines on this week: +3.6 points over 1-step persistence and
+7.7 over 2-step persistence. The 2-step baseline is the fair comparison for the current feature
set — see §1.1.

Three things that headline hides:

1. **One week is not a deployment.** The test week sits immediately after the training window.
   Whether the edge survives months later, when `day_of_year` is far outside anything seen in
   training, is measured in §6.
2. **The model leans heavily on time of day.** Feeding it the same week with time features
   computed in UTC instead of local time drops accuracy from **0.694 to 0.549** ✅ — a 14.5-point
   fall from an 8-hour shift. `app.py` makes the *client* compute `hour_sin`/`hour_cos`, so any
   client that uses UTC gets silently degraded predictions (§3.1).
3. **It never sees the most recent observation.** The newest feature is the count at t−1; the count
   at t, already known when predicting t+1, is unused. For persistence, that one hour of freshness
   is worth **+4.2 points** (0.658 vs 0.617) ✅.

### Design risks ✅

| Risk | Evidence |
|---|---|
| `day_of_year` cannot generalise | The 90-day training window contains only **83 distinct `day_of_year` values** (1–90 minus a data gap on 2–9 Jan, plus 365). **77% of the calendar is never seen**, and tree models cannot extrapolate. The README's own `curl` example sends `day_of_year: 250`. |
| Model size | `max_depth=None` grows trees until every leaf is pure. The 24.8 MB model already holds **281,194 nodes**; the served `tuned_traffic_model_advanced.joblib` is **529 MB** and `traffic_congestion_model.joblib` is **883 MB**. |
| 75% of the data unused | Training uses the first 90 days only (`tune_model.py:78`). |

§6 measures what each of these actually costs.

---

## 1. Accuracy measures

### 1.1 Use the current observation (fix the off-by-one)

Row t carries the label at t+1 as its target, but the lag features start at t−1:

```python
df["target_congestion_label"] = g["congestion_label"].shift(-1)   # label at t+1
df["vehicle_count_lag_1"]     = g["vehicle_count"].shift(1)        # count at t-1  <- newest feature
```

The count at t is known at prediction time and is the freshest signal available. Add
`vehicle_count` and `congestion_label` at t as features, or re-index so that `lag_1` means t. Either
way, update the API contract so the client's most recent reading is the newest feature.

### 1.2 Add seasonal lag features

Traffic is strongly daily- and weekly-periodic, but the current features look back at most a few
hours. Add the count at the **same clock hour as the target**, yesterday and last week.

**Do not use row shifts** (`shift(24)`, `shift(168)`). The data has gaps, so a 24-row shift lands
more than 30 minutes away from "24 hours earlier" for **29% of rows**, and a 168-row shift for
**87%** ✅. Use a time-based lookup instead:

```python
df["hour_key"] = df["timestamp"].dt.round("h")
lookup = (df[["camera_id", "hour_key", "vehicle_count"]]
          .drop_duplicates(["camera_id", "hour_key"], keep="last"))

# The target is t+1, so "same hour yesterday" is 23 h before t, and last week is 167 h before t.
for name, back in (("yesterday", 23), ("last_week", 167)):
    key = pd.DataFrame({"camera_id": df["camera_id"],
                        "hour_key": df["hour_key"] - pd.Timedelta(hours=back)})
    matched = key.merge(lookup, on=["camera_id", "hour_key"], how="left")
    df[f"count_same_hour_{name}"] = matched["vehicle_count"].to_numpy()
```

Rows with no match (the first week, gaps) become NaN, which HistGradientBoosting (§2.2) handles
natively. Pair these with longer rolling statistics (`roll_mean_6/24`, `roll_std_6/24`) and
momentum (`delta_1`, `dev_from_roll24`).

### 1.3 Remove `day_of_year`

Delete it. As a raw integer it is guaranteed to be out of range for most of the year in production.
With one year of data even a cyclical encoding sees each day only once; holiday flags or a
weekend indicator are more defensible ways to capture calendar effects.

### 1.4 Train on the full year with rolling-origin validation

Replace the single 90-day slab with an expanding-window (rolling-origin) evaluation across all
12 months. This uses 4× more data and gives an honest estimate of deployed performance.

### 1.5 Replace `StratifiedKFold` with `TimeSeriesSplit`

`RandomizedSearchCV(cv=3)` uses `StratifiedKFold` for classifiers. Without shuffling, it cuts the
time-sorted data into roughly three contiguous blocks, so two of the three folds are validated by a
model trained partly on *later* data. Hyperparameters are being chosen with future information.

```python
from sklearn.model_selection import TimeSeriesSplit
RandomizedSearchCV(..., cv=TimeSeriesSplit(n_splits=3))
```

### 1.6 Redesign the label

`vehicle_count` is not congestion: congestion is about speed and flow, not presence. A fixed
threshold (`>= 6` = Congested) is applied identically to all 90 cameras regardless of lane count,
road type or field of view. The median count is 4 and p75 is 9 ✅, so "Congested" sits barely above
the global median.

Two fixes, either of which raises the *achievable* ceiling:

- **Per-camera percentile thresholds**, e.g. per-camera terciles, so each camera is judged against
  its own normal.
- **Widen the Moderate band.** It spans only 3–5 vehicles and holds 19% of rows, squeezed between
  two much wider bins (per-class scores in §6).

### 1.7 Report the right metrics

Accuracy alone is misleading with three classes. Report **macro-F1**, a **confusion matrix** and
**per-class precision/recall**, always next to both persistence baselines. `main.py` already imports
`precision_score`, `recall_score` and `f1_score` and never uses them.

---

## 2. Efficiency measures

The served artifact is **529 MB** and `traffic_congestion_model.joblib` is **883 MB** ✅. Neither
can run on a Raspberry Pi, which contradicts the project's "lightweight, edge-deployable" claim.

### 2.1 Cap `max_depth`

`max_depth=None` grows trees until leaves are pure, which is where the size comes from. Cap it at
about 10–20.

### 2.2 Switch to gradient boosting

`HistGradientBoostingClassifier` ships with the installed scikit-learn 1.8.0 ✅, so there is **no new
dependency**, and it is the same algorithm family as LightGBM:

- treats `camera_id` as a **native categorical** (no 90-column one-hot blowup)
- handles **NaN natively**, so seasonal lags don't force row drops
- its artifact size is measured against the forests in §6

```python
from sklearn.ensemble import HistGradientBoostingClassifier

model = HistGradientBoostingClassifier(
    categorical_features=["camera_id"],   # fit on a DataFrame; 90 cameras <= max_bins (255)
    learning_rate=0.05, max_iter=500, max_leaf_nodes=63,
    early_stopping=True, random_state=42,
)
```

LightGBM or XGBoost are the natural next step if more is needed, but prove the gain first.

### 2.3 Drop the one-hot encoder

It feeds 90 sparse columns into unlimited-depth trees. Native categorical handling (§2.2) removes it.

### 2.4 Measure and record

For each candidate, record **accuracy, macro-F1, on-disk size, fit time and single-request
latency**. "Edge-deployable" is a claim that needs a number attached.

---

## 3. Correctness fixes

| # | Issue | Location |
|---|---|---|
| 3.1 | **The client computes the time features.** `/predict` requires `hour_sin`, `hour_cos`, `day_of_week_*` from the caller. A client that uses UTC instead of Singapore time loses 14.5 points of accuracy silently ✅. Accept a timestamp and compute time features server-side, in `Asia/Singapore`, with the same code used in training. | `app.py` |
| 3.2 | **Hardcoded data path** `C:/Users/manut/Downloads/...` does not exist ✅, so `python tune_model.py` fails as documented. Take it as a CLI argument or env var, defaulting to the repo root. | `main.py`, `tune_model.py`, `data_preprocessing.py` |
| 3.3 | **Batch predictions silently dropped.** It accepts a JSON list and predicts every row, then returns only `prediction[0]`. | `app.py:73` |
| 3.4 | **Assumes 3 probability columns.** Raises `IndexError` if a retrain window lacks a class. | `app.py:78` |
| 3.5 | **No input validation.** `vehicle_count_lag_1: -50` is accepted and scored. | `app.py` |
| 3.6 | **`debug=True`**: the Werkzeug debugger allows remote code execution if the server is ever bound beyond localhost. | `app.py:90` |
| 3.7 | **Rolling average rolls across camera boundaries.** Currently masked by the NaN from `shift(1)` at `window=3`, but it breaks silently if the window or lag changes. Use `groupby(...).transform(...)`. | `tune_model.py:42` |
| 3.8 | **`test_model.py` uses the stale 10-feature schema**, so it cannot test the advanced model. | `test_model.py` |
| 3.9 | **Unpinned `requirements.txt`** while shipping `.joblib` pickles. Pin versions and record the training scikit-learn version next to each model. | `requirements.txt` |
| 3.10 | **Repo hygiene.** `.gitignore` says `*.joblib` while `.gitattributes` LFS-tracks them; all three (~1.4 GB) are committed, and so is `__pycache__/app.cpython-312.pyc`. | repo root |

---

## 4. Claims to fix in the README

| README says | Reality ✅ |
|---|---|
| "adaptive learning mechanism" (§1.2, §4.1) | **No adaptive learning exists anywhere.** `main.py` trains once and saves. This is objective #2 of three. |
| `tune_model.py` tunes "on the full dataset" (§4.1) | It trains on the first 90 days and validates on 7; ~75% of the data is unused. |
| Simpler models predicted the majority class "Free Flow" (§3.3) | The majority class is **Congested** (40.8%). |
| "inherent class imbalance" justifies `class_weight='balanced'` | The distribution is 40/19/41, which is mild. |
| "superior performance", "significantly better accuracy" | **No number appears anywhere in the README.** Use §0 and §6. |
| "lightweight, edge-deployable" | The served artifact is 529 MB. |

Also add the prediction horizon (1 hour), the sampling rate (hourly), the **time zone the API
expects**, and a **Limitations** section: counts are a proxy for congestion; one-hot `camera_id`
means new cameras cannot be served; there are no weather, incident or holiday features.

---

## 5. Execution order

**Phase 1: establish ground truth**
1. Benchmark the deployed 529 MB model against both persistence baselines on a common split (§6).
2. Keep the persistence and majority baselines in every evaluation, permanently.

**Phase 2: accuracy.** §1.1 current observation → §1.2 seasonal lags → §1.3 drop `day_of_year` →
§1.4 full year → §1.5 `TimeSeriesSplit`.

**Phase 3: efficiency.** §2.1 cap depth → §2.2 HistGradientBoosting → §2.4 record size and latency.

**Phase 4: label redesign (§1.6).** This is the largest change, so do it once the pipeline is
trustworthy.

**Phase 5: engineering.** §3 fixes (server-side time features first), then the §4 README corrections.

**Stop rule:** once the current observation is a feature, the bar is 1-step persistence:
**0.661 accuracy / 0.604 macro-F1** on the Oct–Dec test set ✅. If a model cannot clear that
convincingly, the bottleneck is the label definition or the hourly sampling rate, not the model.
Fix the label (Phase 4) or change the dataset (see `DATASETS.md`).

---

## 6. Benchmark results

*Pending — measurement in progress.*
