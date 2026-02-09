from flask import Flask, request, jsonify
import joblib
import pandas as pd

# Initialize the Flask application
app = Flask(__name__)

# Load the trained model pipeline
try:
    model_pipeline = joblib.load("tuned_traffic_model_advanced.joblib")
    print("Tuned model with advanced features loaded successfully.")
except FileNotFoundError:
    print("Error: Tuned model file 'tuned_traffic_model_advanced.joblib' not found. Please run the full tune_model.py script to create it.")
    model_pipeline = None
except Exception as e:
    print(f"An error occurred while loading the model: {e}")
    model_pipeline = None

# Define the feature columns the model expects, in order.
# This should match the columns used during training.
EXPECTED_FEATURES = [
    'camera_id', 
    'vehicle_count_lag_1', 'congestion_label_lag_1',
    'vehicle_count_lag_2', 'congestion_label_lag_2',
    'vehicle_count_lag_3', 'congestion_label_lag_3',
    'vehicle_count_rolling_avg', # New feature
    'day_of_year',
    'hour_sin', 'hour_cos',           # New features
    'day_of_week_sin', 'day_of_week_cos' # New features
]

@app.route('/')
def home():
    return "<h1>Traffic Congestion Prediction API</h1><p>Send a POST request to /predict to get a prediction.</p>"

@app.route('/predict', methods=['POST'])
def predict():
    if model_pipeline is None:
        return jsonify({"error": "Model not loaded. Please check server logs."}), 500

    # Get data from the POST request
    json_data = request.get_json(force=True)
    
    # Basic validation
    if not isinstance(json_data, list):
         # If a single record is sent, wrap it in a list for consistent processing
        json_data = [json_data]

    # Convert JSON to DataFrame
    try:
        input_df = pd.DataFrame(json_data)
        # Ensure all expected columns are present
        for col in EXPECTED_FEATURES:
            if col not in input_df.columns:
                return jsonify({"error": f"Missing required feature: {col}"}), 400
        # Reorder columns to match the training order
        input_df = input_df[EXPECTED_FEATURES]
    except Exception as e:
        return jsonify({"error": f"Failed to process input data: {e}"}), 400

    # Make prediction
    try:
        prediction = model_pipeline.predict(input_df)
        prediction_proba = model_pipeline.predict_proba(input_df)
    except Exception as e:
        return jsonify({"error": f"Failed to make prediction: {e}"}), 500

    # Prepare response
    # Congestion labels: 0: free flow, 1: moderate, 2: congested
    congestion_map = {0: "Free Flow", 1: "Moderate", 2: "Congested"}
    
    output = {
        'prediction_label': int(prediction[0]),
        'prediction_text': congestion_map.get(int(prediction[0]), "Unknown"),
        'prediction_probabilities': {
            'free_flow': prediction_proba[0][0],
            'moderate': prediction_proba[0][1],
            'congested': prediction_proba[0][2]
        }
    }
    
    return jsonify(output)

if __name__ == '__main__':
    # To run this app:
    # 1. Open your terminal.
    # 2. Make sure you are in the project directory.
    # 3. Run the command: flask run
    # The app will be available at http://127.0.0.1:5000
    app.run(debug=True, port=5000)
