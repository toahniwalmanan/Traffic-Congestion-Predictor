import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import numpy as np
import joblib
import os
import warnings

# Suppress warnings from scikit-learn about undefined metrics
warnings.filterwarnings("ignore", category=UserWarning)

def load_data(file_path):
    """
    Loads and performs initial preprocessing on the traffic data.
    """
    try:
        df = pd.read_csv(file_path) # Using a subset for faster processing in this step
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values(by=['camera_id', 'timestamp']).reset_index(drop=True)
        if df['vehicle_count'].isnull().any():
            df.dropna(subset=['vehicle_count'], inplace=True)
        print(f"Successfully loaded and processed a subset of data. Shape: {df.shape}")
        return df
    except FileNotFoundError:
        print(f"Error: The file {file_path} was not found.")
        return None
    except Exception as e:
        print(f"An error occurred: {e}")
        return None

def add_congestion_label(df):
    """
    Adds a 'congestion_label' column based on 'vehicle_count' thresholds.
    """
    bins = [-1, 2, 5, float('inf')]
    labels = [0, 1, 2] # 0: free flow, 1: moderate, 2: congested
    df['congestion_label'] = pd.cut(df['vehicle_count'], bins=bins, labels=labels, right=True).astype(int)
    return df

def create_lagged_features(df, lags=[1, 2, 3]):
    """
    Creates lagged features for 'vehicle_count' and 'congestion_label' per camera.
    """
    df_lagged = df.copy()
    df_lagged['target_congestion_label'] = df_lagged.groupby('camera_id')['congestion_label'].shift(-1)
    for lag in lags:
        df_lagged[f'vehicle_count_lag_{lag}'] = df_lagged.groupby('camera_id')['vehicle_count'].shift(lag)
        df_lagged[f'congestion_label_lag_{lag}'] = df_lagged.groupby('camera_id')['congestion_label'].shift(lag)
    df_lagged.dropna(inplace=True)
    return df_lagged

def extract_time_features(df):
    """
    Extracts time-based features from the 'timestamp' column.
    """
    df_time = df.copy()
    df_time['hour'] = df_time['timestamp'].dt.hour
    df_time['day_of_week'] = df_time['timestamp'].dt.dayofweek
    df_time['day_of_year'] = df_time['timestamp'].dt.dayofyear
    return df_time

def train_and_save_model(df, training_window_days=90, model_filename="traffic_congestion_model.joblib"):
    """
    Trains a Logistic Regression model on the initial window and saves it.
    """
    df = df.sort_values(by='timestamp').reset_index(drop=True)
    min_date = df['timestamp'].min()
    
    # Define the initial training window
    train_end_date = min_date + pd.Timedelta(days=training_window_days)
    train_window_df = df[df['timestamp'] <= train_end_date]

    if train_window_df.empty:
        print("Not enough data for the initial training window. Please check the dataset and window size.")
        return

    features = [
        'camera_id', 'vehicle_count_lag_1', 'congestion_label_lag_1',
        'vehicle_count_lag_2', 'congestion_label_lag_2',
        'vehicle_count_lag_3', 'congestion_label_lag_3',
        'hour', 'day_of_week', 'day_of_year'
    ]
    target = 'target_congestion_label'

    X_train = train_window_df[features]
    y_train = train_window_df[target]
    
    # Define the model pipeline
    classifier = RandomForestClassifier(random_state=42, class_weight='balanced', n_jobs=-1)
    categorical_features = ['camera_id', 'day_of_week', 'hour']
    numerical_features = [col for col in X_train.columns if col not in categorical_features]
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features),
            ('num', 'passthrough', numerical_features)
        ],
        remainder='passthrough'
    )
    
    model_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                     ('classifier', classifier)])
    
    print(f"\nTraining Random Forest model on data up to {train_end_date.date()}...")
    # Also print the distribution of the training labels to check for imbalance
    print(f"Training data label distribution:\n{y_train.value_counts(normalize=True)}")
    
    model_pipeline.fit(X_train, y_train)
    print("Model training complete.")

    # Save the trained model
    joblib.dump(model_pipeline, model_filename)
    print(f"Model saved successfully as '{model_filename}'")
    
    return model_pipeline, X_train.columns

if __name__ == "__main__":
    DATA_FILE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'processed_data_2023.csv')
    df_raw = load_data(DATA_FILE_PATH)
    
    if df_raw is not None:
        # Preprocessing
        print("Preprocessing data...")
        df_processed = add_congestion_label(df_raw)
        df_lagged = create_lagged_features(df_processed)
        df_final = extract_time_features(df_lagged)
        print("Preprocessing complete.")
        
        # Train and save the initial model
        train_and_save_model(df_final)
        
        print("\nModel training and saving process is complete.")
    else:
        print("\nFailed to load data. Exiting.")
