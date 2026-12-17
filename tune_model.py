import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import RandomizedSearchCV, train_test_split
import joblib
import os
import warnings

# Suppress warnings
warnings.filterwarnings("ignore", category=UserWarning)

# --- Data Loading and Preprocessing Functions ---
def load_data(file_path):
    try:
        df = pd.read_csv(file_path) # NO nrows limit, loads full dataset
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values(by=['camera_id', 'timestamp']).reset_index(drop=True)
        if df['vehicle_count'].isnull().any():
            df.dropna(subset=['vehicle_count'], inplace=True)
        print(f"Successfully loaded full dataset. Shape: {df.shape}")
        return df
    except Exception as e:
        print(f"An error occurred: {e}")
        return None

def add_congestion_label(df):
    bins = [-1, 2, 5, float('inf')]
    labels = [0, 1, 2]
    df['congestion_label'] = pd.cut(df['vehicle_count'], bins=bins, labels=labels, right=True).astype(int)
    return df

def create_lagged_and_rolling_features(df, lags=[1, 2, 3], window=3):
    df_feat = df.copy()
    df_feat['target_congestion_label'] = df_feat.groupby('camera_id')['congestion_label'].shift(-1)
    
    for lag in lags:
        df_feat[f'vehicle_count_lag_{lag}'] = df_feat.groupby('camera_id')['vehicle_count'].shift(lag)
        df_feat[f'congestion_label_lag_{lag}'] = df_feat.groupby('camera_id')['congestion_label'].shift(lag)
        
    df_feat['vehicle_count_rolling_avg'] = df_feat.groupby('camera_id')['vehicle_count'].shift(1).rolling(window=window).mean()
    
    df_feat.dropna(inplace=True)
    print("Created lagged and rolling average features.")
    return df_feat

def extract_cyclical_time_features(df):
    df_time = df.copy()
    df_time['hour'] = df_time['timestamp'].dt.hour
    df_time['day_of_week'] = df_time['timestamp'].dt.dayofweek
    
    df_time['hour_sin'] = np.sin(2 * np.pi * df_time['hour'] / 24)
    df_time['hour_cos'] = np.cos(2 * np.pi * df_time['hour'] / 24)
    df_time['day_of_week_sin'] = np.sin(2 * np.pi * df_time['day_of_week'] / 7)
    df_time['day_of_week_cos'] = np.cos(2 * np.pi * df_time['day_of_week'] / 7)
    
    df_time['day_of_year'] = df_time['timestamp'].dt.dayofyear
    print("Created cyclical time features.")
    return df_time

if __name__ == "__main__":
    # 1. Load and preprocess data
    DATA_FILE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'processed_data_2023.csv')
    df_raw = load_data(DATA_FILE_PATH)
    if df_raw is None:
        exit()

    print("Preprocessing data with advanced features...")
    df_processed = add_congestion_label(df_raw)
    df_featured = create_lagged_and_rolling_features(df_processed)
    df_final = extract_cyclical_time_features(df_featured)
    print("Preprocessing complete.")
    
    # 2. Create training and testing sets (using time-based split for full data)
    df_final = df_final.sort_values(by='timestamp').reset_index(drop=True)
    min_date = df_final['timestamp'].min()
    split_date = min_date + pd.Timedelta(days=90) # First 90 days for training search
    
    train_df = df_final[df_final['timestamp'] <= split_date]
    test_df = df_final[(df_final['timestamp'] > split_date) & 
                       (df_final['timestamp'] <= split_date + pd.Timedelta(days=7))] # Next 7 days for validation
    
    features = [
        'camera_id', 
        'vehicle_count_lag_1', 'congestion_label_lag_1',
        'vehicle_count_lag_2', 'congestion_label_lag_2',
        'vehicle_count_lag_3', 'congestion_label_lag_3',
        'vehicle_count_rolling_avg',
        'day_of_year',
        'hour_sin', 'hour_cos',
        'day_of_week_sin', 'day_of_week_cos'
    ]
    target = 'target_congestion_label'

    X_train = train_df[features]
    y_train = train_df[target]
    X_test = test_df[features]
    y_test = test_df[target]
    
    if X_test.empty:
        print("Warning: Test set is empty after time-based split. Using a proportional split for test set for evaluation.")
        X_train, X_test, y_train, y_test = train_test_split(df_final[features], df_final[target], test_size=0.2, random_state=42)

    print(f"Data split into {len(X_train)} training samples and {len(X_test)} testing samples for tuning.")

    # 3. Define the model
    # camera_id is handled as a native categorical feature, so no one-hot encoding is needed.
    # Add class_weight='balanced' to trade some accuracy for better Moderate detection (IMPROVEMENTS.md 1.1).
    model = HistGradientBoostingClassifier(categorical_features=['camera_id'], early_stopping=True, random_state=42)

    # 4. Define the hyperparameter grid
    param_grid = {
        'learning_rate': [0.05, 0.1, 0.2],
        'max_iter': [100, 200, 400],
        'max_leaf_nodes': [15, 31, 63],
        'min_samples_leaf': [20, 50, 100],
        'l2_regularization': [0.0, 0.1, 1.0]
    }

    # 5. Set up and run RandomizedSearchCV
    random_search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_grid,
        n_iter=10,  # Tries 10 different parameter combinations
        cv=3,       # Uses 3-fold cross-validation
        verbose=2,
        random_state=42,
        n_jobs=-1   # Uses all available CPU cores
    )

    print("\n--- Starting Hyperparameter Tuning with RandomizedSearchCV (Full Dataset) ---")
    print(f"This will test {random_search.n_iter} different parameter combinations using {random_search.cv}-fold cross-validation.")
    print("This should take a few minutes...")
    
    random_search.fit(X_train, y_train)

    # 6. Print the results
    print("\n--- Hyperparameter Tuning Complete ---")
    print("Best parameters found: ")
    print(random_search.best_params_)
    
    print("\nEvaluating the best model on the test set...")
    best_model = random_search.best_estimator_
    test_score = best_model.score(X_test, y_test)
    print(f"\nAccuracy of the best model on the test set: {test_score:.4f}")

    # 7. Optionally, save the best model
    save_model = input("Do you want to save this tuned model? (yes/no): ").lower()
    if save_model == 'yes':
        joblib.dump(best_model, "tuned_traffic_model_advanced.joblib")
        print("Tuned model with advanced features saved as 'tuned_traffic_model_advanced.joblib'")