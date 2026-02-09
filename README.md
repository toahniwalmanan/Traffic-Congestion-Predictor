# Project Report: Edge-Based Traffic Congestion Predictor

## Executive Summary

This report details the end-to-end development of a machine learning system for predicting short-term traffic congestion. The primary objective was to create a lightweight, edge-deployable solution with an adaptive learning mechanism.

The project began with an analysis of a time-series dataset containing vehicle counts from urban cameras. The development process involved several iterations: initial data preprocessing, baseline model selection, debugging and model refinement, advanced feature engineering, and hyperparameter tuning. The final model, a tuned **`RandomForestClassifier`**, was selected for its superior performance and robustness.

The final system serves this optimized model via a **Flask API**, allowing for real-time predictions based on recent traffic data. This document outlines the complete methodology, system architecture, and provides a comprehensive guide for training, tuning, and demonstrating the final application.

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
4.  [System Architecture and Deployment](#4-system-architecture-and-deployment)
    *   4.1. Project File Structure
    *   4.2. API Service (`app.py`)
5.  [Usage and Demonstration Guide](#5-usage-and-demonstration-guide)
    *   5.1. Prerequisites
    *   5.2. Stage 1: Training the Optimal Model
    *   5.3. Stage 2: Serving the Model via API
    *   5.4. Stage 3: Testing the API
6.  [Conclusion and Future Work](#6-conclusion-and-future-work)
    *   6.1. Conclusion
    *   6.2. Future Work

---

## 1. Introduction

### 1.1. Problem Statement
Urban traffic congestion is a significant problem affecting commute times, fuel consumption, and pollution. Real-time prediction of traffic conditions can empower navigation systems, city planners, and individual drivers to make more informed decisions. The challenge lies in providing these predictions without relying on heavy cloud infrastructure, making a lightweight, edge-deployable system highly desirable.

### 1.2. Project Objectives
*   Design and implement an edge-based system for short-term traffic prediction.
*   Develop an adaptive learning mechanism to maintain long-term performance.
*   Evaluate and optimize the system for accuracy, adaptability, and suitability for edge deployment.

### 1.3. Final Solution Overview
The project successfully culminates in a Python-based machine learning pipeline. The final solution uses a tuned **`RandomForestClassifier`** to predict one of three congestion levels (Free Flow, Moderate, Congested). The model is trained on a rich feature set, including lagged variables, rolling averages, and cyclical time-based features. The optimized model is served via a lightweight Flask API for easy integration and real-time inference.

---

## 2. Dataset Analysis

### 2.1. Description
The dataset consists of processed traffic camera data collected during 2023. It contains timestamped vehicle count information extracted from urban traffic camera feeds.

### 2.2. Core Features
The raw dataset provides several key columns that form the basis of our analysis:
*   `timestamp`: The exact date and time of the data capture.
*   `camera_id`: A unique identifier for each traffic camera location.
*   `vehicle_count`: The number of vehicles detected at that time and location.

### 2.3. Suitability Justification
This dataset was ideal as it provided pre-processed vehicle counts, eliminating the need for computationally expensive object detection at runtime. This aligns perfectly with the goal of creating a lightweight system suitable for edge devices. The time-series nature of the data enables short-term forecasting and supports the development of an adaptive learning mechanism.

---

## 3. Methodology and Model Development

The project followed an iterative development process to arrive at the final, optimized model.

### 3.1. Data Preprocessing
The initial step involved loading the data using `pandas`, converting the `timestamp` column to a proper datetime object, and sorting the data by `camera_id` and `timestamp` to ensure correct chronological order for time-series analysis.

### 3.2. Initial Feature Engineering
The target variable, `congestion_label`, was engineered by binning the `vehicle_count` into three categories:
*   **Label 0 (Free Flow):** 0-2 vehicles
*   **Label 1 (Moderate):** 3-5 vehicles
*   **Label 2 (Congested):** >= 6 vehicles

To provide the model with historical context, **lagged features** were created, representing the `vehicle_count` and `congestion_label` from the previous three time steps for each camera.

### 3.3. Model Selection and Iteration
An initial comparison was performed between `DecisionTree`, `LogisticRegression`, and `RandomForestClassifier`. During this phase, a critical issue was discovered where simpler models consistently predicted the majority class ("Free Flow"), indicating they were unable to capture the complexity of the data. This debugging step was crucial, leading to the selection of the more powerful `RandomForestClassifier` and the implementation of `class_weight='balanced'` to handle the inherent class imbalance in the data.

### 3.4. Advanced Feature Engineering
To further improve performance, the feature set was enhanced:
*   **Cyclical Time Features:** The `hour` and `day_of_week` features were transformed using sine and cosine functions. This allows the model to understand the cyclical nature of time (e.g., hour 23 is close to hour 0), which is a more effective representation than a simple numerical scale.
*   **Rolling Average:** A rolling average of the `vehicle_count` over the last few time steps was added. This provides the model with a smoothed trend of recent traffic, making it less sensitive to sudden, noisy fluctuations.

### 3.5. Hyperparameter Tuning
The `RandomizedSearchCV` library from `scikit-learn` was used to find the optimal settings (hyperparameters) for the `RandomForestClassifier`. This process systematically searches for the best combination of parameters like the number of trees (`n_estimators`) and their depth (`max_depth`), resulting in a model with significantly better predictive accuracy. This is performed in the `tune_model.py` script.

---

## 4. System Architecture and Deployment

### 4.1. Project File Structure
*   `main.py`: A script for initial model training and demonstrating the adaptive learning concept.
*   `tune_model.py`: The primary script for training the final model. It performs hyperparameter tuning on the full dataset with advanced features.
*   `app.py`: A Flask application that loads a saved model and serves it via a `/predict` API endpoint.
*   `test_model.py`: A utility script for debugging saved models.
*   `sample_inputs.jsonl`: A file containing JSON samples for testing the API.
*   `requirements.txt`: A list of all Python dependencies for the project.

### 4.2. API Service (`app.py`)
The `app.py` script provides a simple and effective way to deploy the model.
*   **Loading:** On startup, it loads the saved `tuned_traffic_model_advanced.joblib` file.
*   **Endpoint:** It exposes a `/predict` endpoint that accepts `POST` requests with a JSON payload.
*   **Request Format:** The JSON input must contain all features the model was trained on, including lagged, rolling average, and cyclical features.
*   **Response Format:** The API returns a JSON object containing the predicted label (0, 1, or 2), the corresponding text ("Free Flow", etc.), and the probabilities for each class.

---

## 5. Usage and Demonstration Guide

### 5.1. Prerequisites
Ensure you have Python installed and set up a virtual environment. Install all dependencies by running:
```bash
pip install -r requirements.txt
```

### 5.2. Stage 1: Training the Optimal Model
This step runs the hyperparameter tuning search on the full dataset to find and save the best model. **This script must be run on your local machine and will take a very long time.**

1.  **Execute the script:**
    ```bash
    python tune_model.py
    ```
2.  **Save the model:** When the script finishes, it will prompt you. Type `yes` and press Enter to save the `tuned_traffic_model_advanced.joblib` file.

### 5.3. Stage 2: Serving the Model via API
Once the model is saved, you can serve it with the Flask application.

1.  **Run the API server:**
    ```bash
    flask run
    ```
2.  Keep this terminal running. The server will be active on `http://127.0.0.1:5000`.

### 5.4. Stage 3: Testing the API
Open a **new terminal** and use `curl` or another API client to send prediction requests.

*   **Example `curl` command:**
    ```bash
    curl -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" -d "{\"camera_id\":1001, \"day_of_year\":250, \"vehicle_count_lag_1\":7, \"congestion_label_lag_1\":2, \"vehicle_count_lag_2\":9, \"congestion_label_lag_2\":2, \"vehicle_count_lag_3\":6, \"congestion_label_lag_3\":2, \"vehicle_count_rolling_avg\":7.3, \"hour_sin\":-1.0, \"hour_cos\":0.0, \"day_of_week_sin\":0.0, \"day_of_week_cos\":1.0}"
    ```
*   More examples are available in the `sample_inputs.jsonl` file.

---

## 6. Conclusion and Future Work

### 6.1. Conclusion
This project successfully achieved its goal of developing a robust pipeline for traffic congestion prediction. Through an iterative process of model selection, debugging, feature engineering, and optimization, a high-performing `RandomForestClassifier` was trained and operationalized. The final system is well-structured, with separate components for training, tuning, and serving, making it a solid foundation for a real-world application.

### 6.2. Future Work
*   **Physical Deployment:** Deploy the Flask API on a physical edge device like a Raspberry Pi to test real-world performance.
*   **Live Data Integration:** Replace the static CSV dataset with a live data feed from a traffic camera API.
*   **Front-End Dashboard:** Develop a web-based dashboard that consumes the prediction API to visualize current and predicted traffic conditions on a map.
*   **Advanced Models:** Experiment with gradient boosting libraries like `LightGBM` or `XGBoost`, which could offer further accuracy improvements.