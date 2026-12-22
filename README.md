# Project Report: Edge-Based Traffic Congestion Predictor

## Executive Summary

This report details the end-to-end development of a machine learning system for predicting short-term traffic congestion. The primary objective was to create a lightweight, edge-deployable solution with an adaptive learning mechanism.

The project began with an analysis of a time-series dataset containing hourly vehicle counts from 90 urban traffic cameras in Singapore. The development process involved several iterations: initial data preprocessing, baseline model selection, debugging and model refinement, advanced feature engineering, hyperparameter tuning, and finally a benchmark that led to replacing the original random forest with gradient boosting. The final model, a tuned **`HistGradientBoostingClassifier`**, predicts each camera's congestion level one hour ahead with 73.8% accuracy on the last three months of 2023, compared with 66.1% for a baseline that assumes the next hour will look like the current one. The saved model is 2.6 MB, down from 529 MB for the earlier random forest.

The final system serves this model via a **Flask API**, allowing for real-time predictions based on the last three hours of traffic data. This document outlines the complete methodology, system architecture, and evaluation, and provides a guide for training, tuning, and demonstrating the final application.

---

## Table of Contents

1.  [Introduction](#1-introduction)
    *   1.1. Problem Statement
    *   1.2. Project Objectives
    *   1.3. Final Solution Overview
2.  [Dataset Analysis](#2-dataset-analysis)
    *   2.1. Description
    *   2.2. Core Features
    *   2.3. Suitability Justification
3.  [Methodology and Model Development](#3-methodology-and-model-development)
    *   3.1. Data Preprocessing
    *   3.2. Initial Feature Engineering
    *   3.3. Model Selection and Iteration
    *   3.4. Advanced Feature Engineering
    *   3.5. Hyperparameter Tuning
    *   3.6. Evaluation and the Switch to Gradient Boosting
4.  [System Architecture and Deployment](#4-system-architecture-and-deployment)
    *   4.1. Project File Structure
    *   4.2. API Service (`app.py`)
5.  [Usage and Demonstration Guide](#5-usage-and-demonstration-guide)
    *   5.1. Prerequisites
    *   5.2. Stage 1: Training the Optimal Model
    *   5.3. Stage 2: Serving the Model via API
    *   5.4. Stage 3: Testing the API
    *   5.5. Reproducing the Benchmark
6.  [Conclusion and Future Work](#6-conclusion-and-future-work)
    *   6.1. Conclusion
    *   6.2. Limitations
    *   6.3. Future Work

---

## 1. Introduction

### 1.1. Problem Statement
Urban traffic congestion is a significant problem affecting commute times, fuel consumption, and pollution. Real-time prediction of traffic conditions can empower navigation systems, city planners, and individual drivers to make more informed decisions. The challenge lies in providing these predictions without relying on heavy cloud infrastructure, making a lightweight, edge-deployable system highly desirable.

### 1.2. Project Objectives
*   Design and implement an edge-based system for short-term traffic prediction.
*   Develop an adaptive learning mechanism to maintain long-term performance.
*   Evaluate and optimize the system for accuracy, adaptability, and suitability for edge deployment.

### 1.3. Final Solution Overview
The project culminates in a Python-based machine learning pipeline. The final solution uses a tuned **`HistGradientBoostingClassifier`** to predict which of three congestion levels (Free Flow, Moderate, Congested) a camera will report one hour ahead. The model is trained on lagged vehicle counts, a rolling average, and cyclical time-based features, and the saved model is 2.6 MB. It is served via a lightweight Flask API for easy integration and real-time inference.

---

## 2. Dataset Analysis

### 2.1. Description
The dataset (`processed_data_2023.csv`, stored in this repository with Git LFS) consists of processed traffic camera data from Singapore's public traffic camera feed (data.gov.sg), covering 31 December 2022 to 30 December 2023. It contains 746,917 timestamped vehicle counts from 90 cameras, extracted from camera images taken roughly once an hour (the median gap between readings is 60 minutes). Timestamps are in Singapore time (UTC+8).

### 2.2. Core Features
The raw dataset provides several key columns that form the basis of our analysis:
*   `timestamp`: The exact date and time of the data capture.
*   `camera_id`: A unique identifier for each traffic camera location.
*   `vehicle_count`: The number of vehicles detected at that time and location.

The file also includes the URL of each camera image and each camera's latitude and longitude, which the model does not use.

### 2.3. Suitability Justification
This dataset was ideal as it provided pre-processed vehicle counts, eliminating the need for computationally expensive object detection at runtime. This aligns perfectly with the goal of creating a lightweight system suitable for edge devices. The time-series nature of the data enables short-term forecasting and supports the development of an adaptive learning mechanism. One limitation is that the counts are a proxy for congestion: they measure how many vehicles a camera can see, not speed or flow (see Section 6.2).

---

## 3. Methodology and Model Development

The project followed an iterative development process to arrive at the final, optimized model.

### 3.1. Data Preprocessing
The initial step involved loading the data using `pandas`, converting the `timestamp` column to a proper datetime object, and sorting the data by `camera_id` and `timestamp` to ensure correct chronological order for time-series analysis. Timestamps are kept in Singapore local time, so the time features match local traffic patterns.

### 3.2. Initial Feature Engineering
The target variable, `congestion_label`, was engineered by binning the `vehicle_count` into three categories:
*   **Label 0 (Free Flow):** 0-2 vehicles
*   **Label 1 (Moderate):** 3-5 vehicles
*   **Label 2 (Congested):** >= 6 vehicles

Across the full year, 39.9% of readings are Free Flow, 19.4% Moderate, and 40.8% Congested.

To provide the model with historical context, **lagged features** were created, representing the `vehicle_count` and `congestion_label` from the previous three time steps (the previous three hourly readings) for each camera. The prediction target is the congestion label at the next reading, one hour ahead.

### 3.3. Model Selection and Iteration
An initial comparison was performed between `DecisionTree`, `LogisticRegression`, and `RandomForestClassifier`. During this phase, a critical issue was discovered where the simpler models consistently predicted a single class ("Free Flow"), indicating they were unable to capture the complexity of the data. This debugging step led to the selection of the more powerful `RandomForestClassifier` with `class_weight='balanced'`. The classes are only mildly imbalanced, so the main effect of class weighting is to trade some accuracy for better detection of the smallest class, Moderate (see Section 3.6). The random forest was later replaced by gradient boosting, as described in Section 3.6.

### 3.4. Advanced Feature Engineering
To further improve performance, the feature set was enhanced:
*   **Cyclical Time Features:** The `hour` and `day_of_week` features were transformed using sine and cosine functions. This allows the model to understand the cyclical nature of time (e.g., hour 23 is close to hour 0), which is a more effective representation than a simple numerical scale.
*   **Rolling Average:** A rolling average of the `vehicle_count` over the previous three readings was added. This provides the model with a smoothed trend of recent traffic, making it less sensitive to sudden, noisy fluctuations.

### 3.5. Hyperparameter Tuning
`RandomizedSearchCV` from `scikit-learn` is used to search the final model's hyperparameters: the learning rate, the number of boosting iterations, the number of leaves per tree, the minimum number of samples per leaf, and L2 regularization. It tries 10 combinations with 3-fold cross-validation on the first 90 days of data, then evaluates the best model on the following 7 days. This is performed in the `tune_model.py` script and takes a few minutes.

The best combination found was a learning rate of 0.05, 100 iterations, 63 leaves per tree, at least 20 samples per leaf, and no L2 regularization. In the benchmark (see `IMPROVEMENTS.md`), a tuned configuration scored the same as the default settings, so tuning makes little difference for this data.

### 3.6. Evaluation and the Switch to Gradient Boosting
The models were compared against two simple baselines on two test sets that come after the training data: the 7 days after the training window (1-7 April 2023) and the last three months of the year (October-December 2023). The **persistence** baseline predicts that the next hour's congestion level will equal the current one; the **majority-class** baseline always predicts the most common class.

| Model | Size | Accuracy, Apr 1-7 | Accuracy, Oct-Dec | Macro-F1, Oct-Dec |
|---|---|---|---|---|
| **`HistGradientBoostingClassifier` (final model)** | **2.6 MB** | **74.4%** | **73.8%** | **0.653** |
| `RandomForestClassifier` (previous final model) | 529 MB | 73.2% | 72.3% | 0.646 |
| Persistence baseline | - | 65.8% | 66.1% | 0.604 |
| Majority-class baseline | - | 41.3% | 39.2% | 0.188 |

The random forest beat both baselines, but its unlimited tree depth made the saved model 529 MB, far too large for an edge device. Replacing it with scikit-learn's `HistGradientBoostingClassifier` improved accuracy slightly and made the model roughly 200 times smaller. Gradient boosting also handles `camera_id` natively as a categorical feature, so the one-hot encoding step is no longer needed.

Per class, the final model's F1 score on October-December is 0.817 for Free Flow, 0.815 for Congested, and 0.327 for Moderate. The Moderate class is the hardest to predict for every model tested, which points to the label definition rather than the model as the main remaining limitation. Class weighting (`class_weight='balanced'`) raised the Moderate F1 by about 14 points in the benchmark, at a cost of about 3 points of accuracy; the final model leaves it off.

Full benchmark results, including the effect of each feature, are in [`IMPROVEMENTS.md`](IMPROVEMENTS.md), and the scripts in `benchmark/` reproduce them.

---

## 4. System Architecture and Deployment

### 4.1. Project File Structure
*   `tune_model.py`: The primary script for training the final model. It tunes a `HistGradientBoostingClassifier` on the first 90 days of data, evaluates it on the following 7 days, and saves `tuned_traffic_model_advanced.joblib`.
*   `time_features.py`: The time-feature code shared by `tune_model.py` and `app.py`, so training and serving compute these features the same way.
*   `app.py`: A Flask application that loads `tuned_traffic_model_advanced.joblib` and serves it via a `/predict` API endpoint.
*   `main.py`: The initial training script. It trains a baseline `RandomForestClassifier` on the first 90 days and saves `traffic_congestion_model.joblib`.
*   `data_preprocessing.py`: The early preprocessing script (loading, labelling, lag features, and a time-based split).
*   `test_model.py`: A utility script for debugging saved models. It uses the earlier 10-feature input format, so it works with `traffic_congestion_model.joblib` rather than the served model.
*   `sample_inputs.jsonl`: A file containing hand-written JSON samples for testing the API.
*   `processed_data_2023.csv`: The dataset (Git LFS).
*   `tuned_traffic_model_advanced.joblib`: The served model (2.6 MB, Git LFS).
*   `traffic_congestion_model.joblib`, `tuned_traffic_model.joblib`: Earlier random forest models (883 MB and 24.8 MB, Git LFS).
*   `benchmark/`: Scripts that reproduce the evaluation in Section 3.6.
*   `IMPROVEMENTS.md`: Detailed benchmark results and a prioritized improvement plan.
*   `DATASETS.md`: Free datasets that could address the limitations in Section 6.2.
*   `requirements.txt`: A list of all Python dependencies for the project.

### 4.2. API Service (`app.py`)
The `app.py` script provides a simple and effective way to deploy the model.
*   **Loading:** On startup, it loads the saved `tuned_traffic_model_advanced.joblib` file.
*   **Endpoint:** It exposes a `/predict` endpoint that accepts `POST` requests with a JSON payload.
*   **Request Format:** The JSON input must contain `camera_id`, `timestamp`, the previous three hourly vehicle counts and their congestion labels, and the rolling average of those three counts. The counts are the readings one, two, and three hours before `timestamp`, and the prediction is for the reading one hour after it. Sending the time of the newest count as `timestamp` shifts the time features by an hour, which lowers accuracy on the April test week from 74.4% to 71.3%.
*   **Timestamp:** `timestamp` must be ISO 8601 with a UTC offset, such as `2023-04-04T18:56:58+08:00`. Any offset works: the API converts the time to Singapore time (UTC+8), which the model was trained on, and computes the hour, day-of-week, and day-of-year features from it. A timestamp without an offset is rejected with a 400 error, because guessing its time zone would silently skew predictions.
*   **Batches:** Send a JSON list of records to get a JSON list of results, in the same order. A single record gets a single result. Every record must include every required field; otherwise the request is rejected with an error naming the record and the field.
*   **Response Format:** The API returns a JSON object containing the predicted label (0, 1, or 2), the corresponding text ("Free Flow", etc.), and the probabilities for each class.

---

## 5. Usage and Demonstration Guide

### 5.1. Prerequisites
Ensure you have Python and [Git LFS](https://git-lfs.com) installed. The dataset and the trained models are stored with Git LFS, so after cloning the repository, download them with:
```bash
git lfs pull
```
Then set up a virtual environment and install all dependencies by running:
```bash
pip install -r requirements.txt
```

### 5.2. Stage 1: Training the Optimal Model
This step runs the hyperparameter search on the first 90 days of data, evaluates the best model on the following 7 days, and saves it. It reads `processed_data_2023.csv` from the repository and takes a few minutes (about 2-3 minutes on a 12-core laptop). Run it from the repository folder, so the model is saved where `app.py` looks for it.

1.  **Execute the script:**
    ```bash
    python tune_model.py
    ```
2.  **Save the model:** When the script finishes, it will prompt you. Type `yes` and press Enter to save the `tuned_traffic_model_advanced.joblib` file, replacing the served model.

### 5.3. Stage 2: Serving the Model via API
Once the model is saved, you can serve it with the Flask application.

1.  **Run the API server** from the repository folder:
    ```bash
    flask run
    ```
2.  Keep this terminal running. The server will be active on `http://127.0.0.1:5000`.

### 5.4. Stage 3: Testing the API
Open a **new terminal** and send a prediction request. The example below is a real reading from the April test week, which the model never saw during training: camera 1702 at 18:56 on Tuesday 4 April 2023. Its three previous hourly readings were 21, 20, and 14 vehicles (oldest first; `vehicle_count_lag_1` is the most recent), all Congested. The rolling average of the three readings is 18.33.

*   **Command Prompt, macOS, or Linux (`curl`):**
    ```bash
    curl -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" -d "{\"camera_id\":1702, \"timestamp\":\"2023-04-04T18:56:58+08:00\", \"vehicle_count_lag_1\":14, \"congestion_label_lag_1\":2, \"vehicle_count_lag_2\":20, \"congestion_label_lag_2\":2, \"vehicle_count_lag_3\":21, \"congestion_label_lag_3\":2, \"vehicle_count_rolling_avg\":18.33}"
    ```
*   **Windows PowerShell** (where `curl` is an alias for a different command):
    ```powershell
    Invoke-RestMethod -Method Post -Uri http://127.0.0.1:5000/predict -ContentType "application/json" -Body '{"camera_id":1702, "timestamp":"2023-04-04T18:56:58+08:00", "vehicle_count_lag_1":14, "congestion_label_lag_1":2, "vehicle_count_lag_2":20, "congestion_label_lag_2":2, "vehicle_count_lag_3":21, "congestion_label_lag_3":2, "vehicle_count_rolling_avg":18.33}'
    ```

The API responds with:
```json
{"prediction_label":2,"prediction_probabilities":{"congested":0.9747483126161577,"free_flow":0.00784987030808697,"moderate":0.01740181707575531},"prediction_text":"Congested"}
```
The model predicts Congested with 97% probability, and the camera's next reading, at 19:57, was indeed Congested (12 vehicles).

More examples are available in the `sample_inputs.jsonl` file. These are hand-written rather than taken from the data, and some describe traffic that is unusual for their camera, so their predictions can look surprising.

### 5.5. Reproducing the Benchmark
To re-run the evaluation (the baselines, the served model, and the alternative configurations described in `IMPROVEMENTS.md`), run:
```bash
python benchmark/bench.py
```
It takes about 6 minutes and prints each result as it finishes.

---

## 6. Conclusion and Future Work

### 6.1. Conclusion
This project developed a complete pipeline for short-term traffic congestion prediction, with separate components for training, tuning, and serving. Through an iterative process of model selection, debugging, feature engineering, optimization, and benchmarking, the final `HistGradientBoostingClassifier` predicts the next hour's congestion level with 73.8% accuracy on data from months after its training period, compared with 66.1% for a persistence baseline. At 2.6 MB, the model is now small enough for the edge deployment the project set out to achieve. The adaptive learning mechanism from the project objectives has not been implemented yet; it is the first item under Future Work.

### 6.2. Limitations
*   **Counts are a proxy for congestion:** The labels come from fixed vehicle-count thresholds applied to all 90 cameras, regardless of the road. A count of 6 means something different on a quiet junction than on a busy expressway.
*   **The Moderate class is hard to predict:** Its F1 score is 0.327, compared with over 0.8 for the other two classes.
*   **Hourly data:** Predictions are one hour ahead; the data cannot support minute-level forecasts.
*   **Unknown cameras:** The model only knows the 90 cameras it was trained on. An unknown `camera_id` is accepted but treated as missing information.
*   **Validation method:** The hyperparameter search uses scikit-learn's default stratified cross-validation rather than time-ordered folds, so some folds are validated on data from before their training data. The test results in Section 3.6 use later, unseen data and are not affected.

[`IMPROVEMENTS.md`](IMPROVEMENTS.md) covers these and other known issues in detail.

### 6.3. Future Work
*   **Adaptive Learning:** Retrain on a rolling window of recent data on a schedule, and monitor live accuracy to detect drift, as set out in the project objectives.
*   **Physical Deployment:** Deploy the Flask API on a physical edge device like a Raspberry Pi to test real-world performance. The 2.6 MB model makes this practical.
*   **Live Data Integration:** Replace the static CSV dataset with a live data feed from a traffic camera API, such as Singapore's LTA DataMall (see [`DATASETS.md`](DATASETS.md)).
*   **Better Labels:** Use per-camera thresholds, or move to a speed-based dataset (see [`DATASETS.md`](DATASETS.md)), to address the limitations above.
*   **Front-End Dashboard:** Develop a web-based dashboard that consumes the prediction API to visualize current and predicted traffic conditions on a map, using the camera coordinates included in the dataset.
