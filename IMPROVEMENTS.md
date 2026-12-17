# Model Improvement Plan

Action plan for improving the accuracy and efficiency of the traffic congestion predictor.

Every number marked ✅ was measured directly against `processed_data_2023.csv` and the saved
`.joblib` models, not estimated. Timestamps are Singapore local time (`+08:00`), which is how the
training scripts parse them. §6 has the full benchmark.

**Short version:** the served model works (it beats the naive baselines by 6–7 points of accuracy),
but it is 529 MB. Switching to `HistGradientBoostingClassifier` is slightly *more* accurate at
1.3 MB. After that, feature engineering and tuning add almost nothing; the remaining headroom is in
the label definition and the data.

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

### The shipped models vs simple baselines ✅

Two test sets: the held-out week that the README's own protocol defines (1–7 April 2023, straight
after the 90-day training window; n = 14,637), and the last three months of the year
(1 October – 30 December 2023; n = 193,332), six to nine months after training.

| Predictor | Apr 1–7 accuracy | Apr 1–7 macro-F1 | Oct–Dec accuracy | Oct–Dec macro-F1 |
|---|---|---|---|---|
| Shipped `tuned_traffic_model_advanced.joblib` (served by `app.py`) | **0.732** | **0.658** | **0.723** | **0.646** |
| Shipped `tuned_traffic_model.joblib` | 0.694 | 0.646 | 0.695 | 0.648 |
| Persistence, 1-step: next label = current label | 0.658 | 0.599 | 0.661 | 0.604 |
| Persistence, 2-step: next label = previous label | 0.617 | 0.560 | 0.615 | 0.560 |
| Majority class | 0.413 | 0.195 | 0.392 | 0.188 |

What this shows:

1. **The served model genuinely works.** It beats 1-step persistence by 6–7 points of accuracy, and
   it holds up six to nine months after its training window (0.732 in April, 0.723 in Oct–Dec).
2. **It is fragile to the time zone.** Give the 24.8 MB model the same April week with time features
   computed in UTC instead of local time, and accuracy falls from **0.694 to 0.549** ✅: a 14.5-point
   drop from an 8-hour shift. `app.py` makes the client compute `hour_sin`/`hour_cos`, so a client
   that uses UTC gets silently degraded predictions (§3.1).
3. **Its accuracy costs 529 MB.** A 1.3 MB gradient-boosted model scores higher on the same test
   set (§2.1).
4. **Moderate is the weak class everywhere.** Moderate F1 is 0.28–0.49 for every model and
   persistence baseline, against 0.69–0.83 for Free Flow and Congested ✅. That points at the label
   design more than the model (§1.2).

### Design risks ✅

| Risk | Evidence | Measured cost (§6) |
|---|---|---|
| `day_of_year` cannot generalise | The 90-day window contains only **83 distinct values** (1–90 minus a data gap on 2–9 Jan, plus 365), so **77% of the calendar is never seen**, and tree models cannot extrapolate. The README's own `curl` example sends `day_of_year: 250`. | **None detectable.** Dropping it moves accuracy by +0.02 points, and the shipped models don't degrade in Oct–Dec. Remove it anyway (§1.3). |
| Model size | `max_depth=None` grows trees until every leaf is pure: **281,194 nodes** in the 24.8 MB model and **6,010,430** in the served 529 MB one. `traffic_congestion_model.joblib` is **883 MB**. | A 1.3 MB HistGradientBoosting model is 2.1 points more accurate. |
| 75% of the data unused | Training uses the first 90 days only (`tune_model.py:78`). | Not isolated: the retrained models use 9 months but also change the model. |

---

## 1. Accuracy measures

Each measure lists its measured effect on the Oct–Dec test set (§6). The model type (§2.1) and the
class weighting matter; feature engineering and tuning barely do.

### 1.1 Choose class weighting deliberately

Adding `class_weight="balanced"` to the tuned HistGradientBoosting configuration (H → I in §6) ✅:

| | Unweighted | Balanced | Change (points) |
|---|---|---|---|
| Accuracy | 0.747 | 0.718 | −2.9 |
| Macro-F1 | 0.665 | 0.695 | +3.0 |
| Moderate F1 | 0.345 | 0.486 | +14.1 |

Balanced weighting makes the model predict Moderate more often: it catches far more Moderate hours,
at the cost of some errors elsewhere. Neither setting is "right". Choose based on what the
predictions are for, and report both numbers. The README justifies `class_weight='balanced'` with
"inherent class imbalance", but the classes are 40/19/41; the real effect is the trade-off above.

### 1.2 Redesign the label: the biggest remaining lever

`vehicle_count` is not congestion: congestion is about speed and flow, not presence. A fixed
threshold (`>= 6` = Congested) is applied identically to all 90 cameras regardless of lane count,
road type or field of view. The median count is 4 and p75 is 9 ✅, so "Congested" sits barely above
the global median.

No model gets Moderate F1 above 0.49 ✅, and after switching to HistGradientBoosting, all the feature
engineering together adds only 0.3 points while tuning adds nothing (§6). The model side is close
to exhausted for this label and this sampling rate. The remaining headroom is in *what* is being
predicted:

- **Per-camera percentile thresholds**, e.g. per-camera terciles, so each camera is judged against
  its own normal.
- **Widen the Moderate band.** It spans only 3–5 vehicles and holds 19% of rows, squeezed between
  two much wider bins.
- **Change the data.** Speed-based datasets remove the proxy altogether (see `DATASETS.md`).

### 1.3 Remove `day_of_year`

Measured effect: +0.02 points, i.e. none. Remove it anyway: it adds nothing, it is a required API
input that clients can get wrong, and it is out of range for most of the year. With one year of data
even a cyclical encoding sees each day only once; holiday flags are a more defensible calendar
feature.

### 1.4 Add seasonal lag features (time-aligned)

Measured effect: +0.14 points accuracy, +0.16 macro-F1. Small, because the hour-of-day and
day-of-week features already capture most of the daily and weekly pattern.

If you add them, **do not use row shifts** (`shift(24)`, `shift(168)`). The data has gaps, so a
24-row shift lands more than 30 minutes away from "24 hours earlier" for **29% of rows**, and a
168-row shift for **87%** ✅. Use a time-based lookup:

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

Rows with no match (the first week, gaps) become NaN, which HistGradientBoosting handles natively.
Longer rolling statistics (`roll_mean_6/24`, `roll_std_6/24`) and momentum (`delta_1`,
`dev_from_roll24`) added a further +0.07 points.

### 1.5 Use the current observation (fix the off-by-one)

Row t carries the label at t+1 as its target, but the lag features start at t−1:

```python
df["target_congestion_label"] = g["congestion_label"].shift(-1)   # label at t+1
df["vehicle_count_lag_1"]     = g["vehicle_count"].shift(1)        # count at t-1  <- newest feature
```

The count at t is known at prediction time, yet unused. Measured effect on the model: **+0.08
points**, even though the same hour of freshness is worth +4.6 points to persistence ✅; the
time-of-day features already carry most of that information. Do it anyway for clearer API
semantics: the client's newest reading should be the newest feature.

### 1.6 Train on the full year; validate with `TimeSeriesSplit`

Replace the single 90-day slab with an expanding-window (rolling-origin) evaluation across all
12 months.

`RandomizedSearchCV(cv=3)` uses `StratifiedKFold` for classifiers. Without shuffling, it cuts the
time-sorted data into roughly three contiguous blocks, so two of the three folds are validated by a
model trained partly on *later* data:

```python
from sklearn.model_selection import TimeSeriesSplit
RandomizedSearchCV(..., cv=TimeSeriesSplit(n_splits=3))
```

Not measured in isolation. Since tuning added nothing in §6, the point is an honest performance
estimate rather than better parameters.

### 1.7 Report the right metrics

Accuracy alone is misleading with three classes. Report **macro-F1**, a **confusion matrix** and
**per-class precision/recall**, always next to both persistence baselines. `main.py` already imports
`precision_score`, `recall_score` and `f1_score` and never uses them.

---

## 2. Efficiency measures

The served artifact is **529 MB** and `traffic_congestion_model.joblib` is **883 MB** ✅. Neither
can run on a Raspberry Pi, which contradicts the project's "lightweight, edge-deployable" claim.

### 2.1 Switch to `HistGradientBoostingClassifier`: the biggest single improvement

Measured on Oct–Dec, using the served model's features minus `day_of_year` ✅:

| | Served random forest | HistGradientBoosting, defaults |
|---|---|---|
| Accuracy | 0.723 | **0.745** |
| Macro-F1 | 0.646 | **0.662** |
| Size on disk | 529 MB | **1.3 MB** |
| Single-request latency | 49 ms | 57 ms |

That is **+2.1 points of accuracy at 1/395th of the size**, with **no new dependency**: it ships with
the installed scikit-learn 1.8.0. It's the one change that improves accuracy and size together. It
treats `camera_id` as a native categorical (no 90-column one-hot) and handles NaN natively. With
`class_weight="balanced"` it reaches 0.695 macro-F1 at 4.6 MB (§1.1).

```python
from sklearn.ensemble import HistGradientBoostingClassifier

model = HistGradientBoostingClassifier(
    categorical_features=["camera_id"],   # fit on a DataFrame; 90 cameras <= max_bins (255)
    early_stopping=True,
    random_state=42,
    # class_weight="balanced",            # see §1.1
)
```

### 2.2 Skip hyperparameter tuning for now

A tuned configuration (`learning_rate=0.05`, `max_iter=500`, `max_leaf_nodes=63`) scored −0.05
points of accuracy and identical macro-F1 compared with the defaults, while being 4× larger (5.4 MB)
and about twice as slow per request (137 ms vs 72 ms) ✅. The defaults are already at the ceiling
for this data.

### 2.3 If you keep a random forest, cap `max_depth`

`max_depth=None` grows trees until every leaf is pure, which is where the 529 MB comes from. A
depth-12 forest is 27 MB (19× smaller) and has higher macro-F1 (0.659 vs 0.646), but 3.6 points
lower accuracy ✅. That comparison also changes the training window (9 months vs 90 days). A
class-weighted HistGradientBoosting model beats it on accuracy, macro-F1, Moderate F1 and size;
only per-request latency favours the forest.

### 2.4 Measure and record

For each candidate, record **accuracy, macro-F1, on-disk size, fit time and single-request
latency**. Latency doesn't separate these models: it was 38–137 ms for all of them and barely
tracks size (49 ms for the 529 MB forest, 57 ms for the 1.3 MB booster), so per-call overhead
dominates. Size and accuracy are what distinguish them.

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
| "inherent class imbalance" justifies `class_weight='balanced'` | The distribution is 40/19/41, which is mild. The real effect is a trade-off between accuracy and Moderate-class F1 (§1.1). |
| "superior performance", "significantly better accuracy" | **No number appears anywhere in the README.** The served model does beat the baselines (§0), so add the numbers. |
| "lightweight, edge-deployable" | The served artifact is 529 MB. A 1.3 MB model is more accurate (§2.1). |

Also add the prediction horizon (1 hour), the sampling rate (hourly), the **time zone the API
expects**, and a **Limitations** section: counts are a proxy for congestion; one-hot `camera_id`
means new cameras cannot be served; there are no weather, incident or holiday features.

---

## 5. Execution order

Ordered by measured impact (§6).

1. **Switch to HistGradientBoosting (§2.1).** The largest measured gain, and it fixes the size
   problem.
2. **Choose the class weighting (§1.1)**, based on whether raw accuracy or catching Moderate
   congestion matters more.
3. **Fix correctness (§3)**, starting with server-side time features (§3.1).
4. **Correct the README (§4)** with the measured numbers.
5. **Redesign the label (§1.2) or move to better data (`DATASETS.md`).** This is where the remaining
   headroom is.

Low measured impact, so do these while you're in the code but don't expect accuracy from them:
§1.3 drop `day_of_year`, §1.4 seasonal lags, §1.5 current observation, §1.6 full-year training with
`TimeSeriesSplit`.

**Where the ceiling is:** every HistGradientBoosting configuration clears 1-step persistence
(0.661 accuracy / 0.604 macro-F1 on Oct–Dec): by 8.3–8.6 points of accuracy unweighted, or
5.6 points with balanced weighting, which trades accuracy for macro-F1. Feature engineering adds
0.3 points and tuning nothing. That is the signature of a model near the ceiling of its label and
data, so more modelling won't help much; §1.2 and `DATASETS.md` will.

---

## 6. Benchmark results ✅

### Protocol

- **Features** are computed in Singapore local time, as in training. Every model in a table is
  scored on the same rows.
- **Shipped models** are evaluated as committed; the training scripts train on the first 90 days.
- **Retrained models** are trained on 1 Jan – 30 Sep 2023 (553,225 rows) and tested on
  1 Oct – 30 Dec 2023 (193,332 rows).
- **Random forests** use `class_weight='balanced'`, as in the original code. HistGradientBoosting is
  unweighted except in configuration I, and uses early stopping on a random 10% of its training
  data; the test set is never touched.
- **Size** is the uncompressed `.joblib` file on disk. **Latency** is the median of 100 single-row
  `predict` + `predict_proba` calls (the model work in one `/predict` request), with random forests
  at `n_jobs=1`. Measured on a 12-core Windows laptop with scikit-learn 1.8.0.

### 6.1 Baselines and shipped models

| Predictor | Test | Accuracy | Macro-F1 | F1 Moderate | Size | Latency |
|---|---|---|---|---|---|---|
| Persistence, 1-step | Apr 1–7 | 0.6583 | 0.5993 | 0.3112 | — | — |
| Persistence, 2-step | Apr 1–7 | 0.6167 | 0.5600 | 0.2828 | — | — |
| Majority class | Apr 1–7 | 0.4125 | 0.1947 | 0.0000 | — | — |
| Shipped `tuned_traffic_model.joblib` | Apr 1–7 | 0.6939 | 0.6459 | 0.3815 | 24.8 MB | 38 ms |
| Shipped `tuned_traffic_model_advanced.joblib` | Apr 1–7 | 0.7316 | 0.6577 | 0.3539 | 529 MB | 49 ms |
| Persistence, 1-step | Oct–Dec | 0.6612 | 0.6037 | 0.3205 | — | — |
| Persistence, 2-step | Oct–Dec | 0.6148 | 0.5600 | 0.2905 | — | — |
| Majority class | Oct–Dec | 0.3920 | 0.1877 | 0.0000 | — | — |
| Shipped `tuned_traffic_model.joblib` | Oct–Dec | 0.6950 | 0.6477 | 0.3868 | 24.8 MB | 38 ms |
| Shipped `tuned_traffic_model_advanced.joblib` | Oct–Dec | 0.7234 | 0.6463 | 0.3313 | 529 MB | 49 ms |

The served model has 100 trees, `max_depth=None`, `min_samples_split=5`, `min_samples_leaf=1`, and
6,010,430 nodes.

### 6.2 Retrained models (Oct–Dec test)

| | Configuration | Features | Accuracy | Macro-F1 | F1 Moderate | Size | Latency | Fit |
|---|---|---|---|---|---|---|---|---|
| B | Random forest, original features, `max_depth=12` | 13 | 0.6876 | 0.6587 | 0.4322 | 27.2 MB | 44 ms | 33 s |
| C | B without `day_of_year` | 12 | 0.6878 | 0.6602 | 0.4341 | 27.7 MB | 38 ms | 36 s |
| D | HistGradientBoosting, C's features | 12 | 0.7446 | 0.6619 | 0.3401 | 1.34 MB | 57 ms | 39 s |
| E | D + current observation | 14 | 0.7454 | 0.6621 | 0.3386 | 1.34 MB | 59 ms | 19 s |
| F | E + seasonal lags (time-aligned) | 18 | 0.7468 | 0.6637 | 0.3413 | 1.34 MB | 57 ms | 22 s |
| G | F + rolling and momentum features | 25 | **0.7475** | 0.6651 | 0.3443 | 1.32 MB | 72 ms | 33 s |
| H | G, tuned | 25 | 0.7470 | 0.6651 | 0.3449 | 5.39 MB | 137 ms | 128 s |
| I | H + `class_weight="balanced"` | 25 | 0.7176 | **0.6947** | **0.4861** | 4.57 MB | 77 ms | 97 s |

### 6.3 Effect of each change

All deltas are in percentage points.

| Change | Compared | Δ accuracy | Δ macro-F1 | Other |
|---|---|---|---|---|
| Random forest → HistGradientBoosting | served → D | **+2.12** | **+1.56** | 529 MB → 1.3 MB |
| `class_weight="balanced"` | H → I | −2.94 | **+2.96** | Moderate F1 +14.1 |
| Cap forest depth at 12 (and 9-month training) | served → B | −3.58 | +1.24 | 529 MB → 27 MB |
| Drop `day_of_year` | B → C | +0.02 | +0.15 | — |
| Add current observation | D → E | +0.08 | +0.02 | — |
| Add seasonal lags | E → F | +0.14 | +0.16 | — |
| Add rolling and momentum features | F → G | +0.07 | +0.14 | — |
| Tune hyperparameters | G → H | −0.05 | 0.00 | 4× larger, about 2× slower |

### 6.4 Conclusions

1. **Model type is the lever.** HistGradientBoosting beats the served forest on accuracy and macro-F1
   at 1/395th of the size.
2. **Class weighting is a trade-off, not a free gain.** It moves about 3 points between accuracy and
   macro-F1.
3. **Feature engineering is nearly exhausted.** All the new features together add 0.3 points;
   tuning adds nothing and costs size.
4. **`day_of_year` is harmless in practice but useless.** It's still worth removing to simplify the
   API.
5. **Moderate is the bottleneck.** No model gets its F1 above 0.49, so the next gains come from the
   label (§1.2) or the data (`DATASETS.md`).
6. **Latency doesn't separate the models.** Choose on accuracy, macro-F1 and size.
