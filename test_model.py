import joblib
import pandas as pd

def test_saved_model(model_path="traffic_congestion_model.joblib"):
    """
    Loads a saved model and tests it with predefined sample inputs.
    """
    # --- Load Model ---
    try:
        model_pipeline = joblib.load(model_path)
        print(f"Model '{model_path}' loaded successfully.\n")
    except FileNotFoundError:
        print(f"Error: Model file '{model_path}' not found. Please run main.py first.")
        return
    except Exception as e:
        print(f"An error occurred while loading the model: {e}")
        return

    # --- Define Sample Inputs ---
    samples = {
        "Low Traffic (Expected Free Flow)": {
            "camera_id": 1001, "hour": 3, "day_of_week": 2, "day_of_year": 20,
            "vehicle_count_lag_1": 1, "congestion_label_lag_1": 0,
            "vehicle_count_lag_2": 0, "congestion_label_lag_2": 0,
            "vehicle_count_lag_3": 2, "congestion_label_lag_3": 0
        },
        "Moderate Traffic (Expected Moderate)": {
            "camera_id": 1001, "hour": 10, "day_of_week": 3, "day_of_year": 100,
            "vehicle_count_lag_1": 4, "congestion_label_lag_1": 1,
            "vehicle_count_lag_2": 3, "congestion_label_lag_2": 1,
            "vehicle_count_lag_3": 5, "congestion_label_lag_3": 1
        },
        "Congested Traffic (Expected Congested)": {
            "camera_id": 1001, "hour": 18, "day_of_week": 0, "day_of_year": 250,
            "vehicle_count_lag_1": 7, "congestion_label_lag_1": 2,
            "vehicle_count_lag_2": 9, "congestion_label_lag_2": 2,
            "vehicle_count_lag_3": 6, "congestion_label_lag_3": 2
        },
        "Transitioning to Congested (Expected Moderate/Congested)": {
            "camera_id": 1001, "hour": 8, "day_of_week": 1, "day_of_year": 50,
            "vehicle_count_lag_1": 3, "congestion_label_lag_1": 1,
            "vehicle_count_lag_2": 5, "congestion_label_lag_2": 1,
            "vehicle_count_lag_3": 7, "congestion_label_lag_3": 2
        }
    }

    # --- Test Each Sample ---
    congestion_map = {0: "Free Flow", 1: "Moderate", 2: "Congested"}
    expected_features_order = [
        'camera_id', 'vehicle_count_lag_1', 'congestion_label_lag_1',
        'vehicle_count_lag_2', 'congestion_label_lag_2',
        'vehicle_count_lag_3', 'congestion_label_lag_3',
        'hour', 'day_of_week', 'day_of_year'
    ]

    for description, data in samples.items():
        print(f"--- Testing: {description} ---")
        
        # Convert single sample to a DataFrame
        input_df = pd.DataFrame([data])
        
        # Ensure column order is correct
        try:
            input_df = input_df[expected_features_order]
        except KeyError as e:
            print(f"  [Error] Input data is missing a feature: {e}")
            continue
            
        # Make prediction
        try:
            prediction = model_pipeline.predict(input_df)
            prediction_proba = model_pipeline.predict_proba(input_df)
            
            pred_label = int(prediction[0])
            pred_text = congestion_map.get(pred_label, "Unknown")
            
            print(f"  Input Data: {data}")
            print(f"  Predicted Label: {pred_label} ('{pred_text}')")
            print(f"  Probabilities: [Free Flow: {prediction_proba[0][0]:.2f}, Moderate: {prediction_proba[0][1]:.2f}, Congested: {prediction_proba[0][2]:.2f}]\n")

        except Exception as e:
            print(f"  [Error] Failed to make a prediction: {e}\n")


if __name__ == '__main__':
    test_saved_model()
