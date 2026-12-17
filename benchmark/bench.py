"""Benchmark behind IMPROVEMENTS.md section 6: baselines, the shipped models, and retrained alternatives.

    python benchmark/bench.py                  # everything (about 6 minutes on a 12-core laptop)
    python benchmark/bench.py --skip-shipped   # skip loading the 529 MB shipped model

Results print as each one finishes and are saved to benchmark/results.csv.
Accuracy and F1 are deterministic; size, latency and fit time vary by machine.
"""
import argparse
import gc
import os
import tempfile
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from build_features import DEFAULT_DATA, REPO_ROOT, build_features

warnings.filterwarnings("ignore")

LAGS = ["vehicle_count_lag_1", "congestion_label_lag_1", "vehicle_count_lag_2",
        "congestion_label_lag_2", "vehicle_count_lag_3", "congestion_label_lag_3"]
CYCLICAL = ["hour_sin", "hour_cos", "day_of_week_sin", "day_of_week_cos"]

# Feature sets: the two the shipped models were trained on, then each addition in the ladder
SHIPPED_10 = ["camera_id"] + LAGS + ["hour", "day_of_week", "day_of_year"]
ORIGINAL = ["camera_id"] + LAGS + ["vehicle_count_rolling_avg", "day_of_year"] + CYCLICAL
NO_DAY_OF_YEAR = [f for f in ORIGINAL if f != "day_of_year"]
WITH_CURRENT = NO_DAY_OF_YEAR + ["vehicle_count", "congestion_label"]
WITH_SEASONAL = WITH_CURRENT + ["count_same_hour_yesterday", "label_same_hour_yesterday",
                                "count_same_hour_last_week", "label_same_hour_last_week"]
FULL = WITH_SEASONAL + ["roll_mean_6", "roll_std_6", "roll_mean_24", "roll_std_24",
                        "delta_1", "dev_from_roll24", "is_weekend"]

TEST_START = pd.Timestamp("2023-10-01")
TUNED = dict(learning_rate=0.05, max_iter=500, max_leaf_nodes=63)


def random_forest(**params):
    """The original model family: one-hot camera_id into a class-weighted forest."""
    prep = ColumnTransformer([("camera", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                               ["camera_id"])], remainder="passthrough")
    forest = RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                    random_state=42, n_jobs=-1, **params)
    return Pipeline([("preprocessor", prep), ("classifier", forest)])


def gradient_boosting(**params):
    """The configuration recommended in IMPROVEMENTS.md section 2.1."""
    return HistGradientBoostingClassifier(categorical_features=["camera_id"], early_stopping=True,
                                          random_state=42, **params)


LADDER = [
    ("B  RF, original 13 features, max_depth=12", random_forest, ORIGINAL, dict(max_depth=12)),
    ("C  RF, drop day_of_year, max_depth=12", random_forest, NO_DAY_OF_YEAR, dict(max_depth=12)),
    ("D  HistGB, drop day_of_year", gradient_boosting, NO_DAY_OF_YEAR, {}),
    ("E  HistGB + current observation (t)", gradient_boosting, WITH_CURRENT, {}),
    ("F  HistGB + seasonal lags (time-aligned)", gradient_boosting, WITH_SEASONAL, {}),
    ("G  HistGB + rolling/momentum features", gradient_boosting, FULL, {}),
    ("H  HistGB full, tuned", gradient_boosting, FULL, TUNED),
    ("I  HistGB full, tuned + class_weight=balanced", gradient_boosting, FULL,
     dict(TUNED, class_weight="balanced")),
]


def split(df):
    """Return (train, test, readme_week).

    train/test is Jan-Sep vs Oct-Dec 2023. readme_week is the 7 days after the first 90, the test week
    of the README's own protocol. Sorting on (timestamp, camera_id) fixes the row order, because model
    fits depend on it and all 90 cameras share timestamps.
    """
    df = (df.dropna(subset=LAGS + ["vehicle_count_rolling_avg"])
            .sort_values(["timestamp", "camera_id"]).reset_index(drop=True))
    week_start = df["timestamp"].min() + pd.Timedelta(days=90)
    readme_week = df[(df["timestamp"] > week_start) & (df["timestamp"] <= week_start + pd.Timedelta(days=7))]
    return df[df["timestamp"] < TEST_START], df[df["timestamp"] >= TEST_START], readme_week


def metrics(y_true, y_pred):
    f1 = f1_score(y_true, y_pred, average=None, labels=[0, 1, 2])
    return dict(accuracy=accuracy_score(y_true, y_pred), macro_f1=f1.mean(),
                f1_free_flow=f1[0], f1_moderate=f1[1], f1_congested=f1[2])


def latency_ms(model, X, n=100):
    """Median time for predict + predict_proba on one row: the model work in one /predict request."""
    model.predict_proba(X.iloc[[0]])
    times = []
    for i in range(n):
        row = X.iloc[[i]]
        start = time.perf_counter()
        model.predict(row)
        model.predict_proba(row)
        times.append(time.perf_counter() - start)
    return float(np.median(times) * 1000)


def size_mb(model):
    """Size of the model saved the way the project saves models (uncompressed joblib)."""
    f = tempfile.NamedTemporaryFile(suffix=".joblib", delete=False)
    f.close()
    try:
        joblib.dump(model, f.name)
        return os.path.getsize(f.name) / 1e6
    finally:
        os.unlink(f.name)


def final_estimator(model):
    return model.steps[-1][1] if isinstance(model, Pipeline) else model


def set_n_jobs(model, n_jobs):
    """Random forests predict in parallel; estimators without n_jobs (e.g. HistGradientBoosting) are left alone."""
    estimator = final_estimator(model)
    if "n_jobs" in estimator.get_params():
        estimator.set_params(n_jobs=n_jobs)


def describe(model):
    """One-line summary of a saved model, whichever estimator tune_model.py produced it with."""
    estimator = final_estimator(model)
    if isinstance(estimator, RandomForestClassifier):
        nodes = sum(tree.tree_.node_count for tree in estimator.estimators_)
        return (f"RandomForestClassifier n_estimators={estimator.n_estimators} max_depth={estimator.max_depth} "
                f"min_samples_split={estimator.min_samples_split} "
                f"min_samples_leaf={estimator.min_samples_leaf} nodes={nodes:,}")
    if isinstance(estimator, HistGradientBoostingClassifier):
        return (f"HistGradientBoostingClassifier iterations={estimator.n_iter_} "
                f"learning_rate={estimator.learning_rate} max_leaf_nodes={estimator.max_leaf_nodes}")
    return type(estimator).__name__


def record(rows, out, **row):
    rows.append(row)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(" | ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)


def run_baselines(train, test, readme_week, rows, out):
    for label, data in (("Apr 1-7", readme_week), ("Oct-Dec", test)):
        y = data["target"]
        record(rows, out, model="persistence 1-step", test=label, **metrics(y, data["congestion_label"]))
        record(rows, out, model="persistence 2-step", test=label, **metrics(y, data["congestion_label_lag_1"]))
        record(rows, out, model="majority class", test=label,
               **metrics(y, np.full(len(data), train["target"].mode()[0])))


def run_shipped(test, readme_week, models_dir, rows, out):
    for name, filename, features in (
            ("shipped tuned_traffic_model", "tuned_traffic_model.joblib", SHIPPED_10),
            ("shipped tuned_traffic_model_advanced (app.py)", "tuned_traffic_model_advanced.joblib", ORIGINAL)):
        path = Path(models_dir) / filename
        try:
            model = joblib.load(path)
        except MemoryError:
            print(f"SKIPPED {name}: not enough memory to load {path.name}", flush=True)
            continue
        print(f"{name}: {describe(model)}", flush=True)
        set_n_jobs(model, 1)
        latency = latency_ms(model, readme_week[features])
        set_n_jobs(model, -1)
        for label, data in (("Apr 1-7", readme_week), ("Oct-Dec", test)):
            record(rows, out, model=name, test=label, **metrics(data["target"], model.predict(data[features])),
                   size_mb=path.stat().st_size / 1e6, latency_ms=latency)
        del model
        gc.collect()


def run_ladder(train, test, rows, out):
    print(f"retrained models: train n={len(train):,} "
          f"({train['timestamp'].min():%Y-%m-%d}..{train['timestamp'].max():%Y-%m-%d}), "
          f"test n={len(test):,} ({test['timestamp'].min():%Y-%m-%d}..{test['timestamp'].max():%Y-%m-%d})",
          flush=True)
    for name, make, features, params in LADDER:
        model = make(**params)
        start = time.time()
        model.fit(train[features], train["target"])
        fit_s = time.time() - start
        predictions = model.predict(test[features])
        set_n_jobs(model, 1)
        record(rows, out, model=name, test="Oct-Dec", **metrics(test["target"], predictions),
               size_mb=size_mb(model), latency_ms=latency_ms(model, test[features]), fit_s=fit_s,
               n_features=len(features))
        del model
        gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=DEFAULT_DATA, help="path to processed_data_2023.csv")
    parser.add_argument("--models-dir", default=REPO_ROOT, help="folder holding the shipped .joblib models")
    parser.add_argument("--out", default=Path(__file__).resolve().parent / "results.csv", help="results CSV")
    parser.add_argument("--skip-shipped", action="store_true", help="don't load the shipped models")
    args = parser.parse_args()

    print("building features...", flush=True)
    train, test, readme_week = split(build_features(args.data))
    rows = []
    run_baselines(train, test, readme_week, rows, args.out)
    if not args.skip_shipped:
        run_shipped(test, readme_week, args.models_dir, rows, args.out)
    run_ladder(train, test, rows, args.out)
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
