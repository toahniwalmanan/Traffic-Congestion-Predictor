import os
import pandas as pd
from sklearn.model_selection import train_test_split # Not using directly for time series split, but good to have for other cases

def load_data(file_path):
    """
    Loads the traffic data from a CSV file into a Pandas DataFrame.
    
    Args:
        file_path (str): The path to the CSV file.
        
    Returns:
        pd.DataFrame: The loaded DataFrame.
    """
    try:
        df = pd.read_csv(file_path)
        
        # Convert timestamp to datetime
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # Sort data by camera_id and timestamp
        df = df.sort_values(by=['camera_id', 'timestamp']).reset_index(drop=True)
        
        # Handle missing values in vehicle_count
        if df['vehicle_count'].isnull().any():
            initial_rows = len(df)
            df.dropna(subset=['vehicle_count'], inplace=True)
            print(f"Warning: Dropped {initial_rows - len(df)} rows with missing 'vehicle_count'.")
            
        print(f"Successfully loaded and preprocessed data from {file_path}. Shape: {df.shape}")
        print("First 5 rows after sorting and handling missing values:")
        print(df.head())
        return df
    except FileNotFoundError:
        print(f"Error: The file {file_path} was not found.")
        return None
    except Exception as e:
        print(f"An error occurred while loading the data: {e}")
        return None

def add_congestion_label(df):
    """
    Adds a 'congestion_label' column based on 'vehicle_count' thresholds.
    
    Args:
        df (pd.DataFrame): The input DataFrame with 'vehicle_count'.
        
    Returns:
        pd.DataFrame: The DataFrame with the new 'congestion_label' column.
    """
    # Define the bins and labels
    bins = [-1, 2, 5, float('inf')]
    labels = [0, 1, 2] # 0: free flow, 1: moderate, 2: congested
    
    df['congestion_label'] = pd.cut(df['vehicle_count'], bins=bins, labels=labels, right=True).astype(int)
    print("\nAdded 'congestion_label' based on vehicle count.")
    print(df[['vehicle_count', 'congestion_label']].head())
    return df

def create_lagged_features(df, lags=[1, 2, 3]):
    """
    Creates lagged features for 'vehicle_count' and 'congestion_label' per camera.
    The target variable 'target_congestion_label' is the 'congestion_label' at t+1.
    
    Args:
        df (pd.DataFrame): The input DataFrame with 'vehicle_count' and 'congestion_label'.
        lags (list): A list of integer lags to create.
        
    Returns:
        pd.DataFrame: The DataFrame with new lagged features and the target variable.
    """
    df_lagged = df.copy()
    
    # Create target variable (congestion_label at t+1)
    df_lagged['target_congestion_label'] = df_lagged.groupby('camera_id')['congestion_label'].shift(-1)
    
    for lag in lags:
        df_lagged[f'vehicle_count_lag_{lag}'] = df_lagged.groupby('camera_id')['vehicle_count'].shift(lag)
        df_lagged[f'congestion_label_lag_{lag}'] = df_lagged.groupby('camera_id')['congestion_label'].shift(lag)
        
    # Drop rows with NaN values resulting from lags (first few rows for each camera)
    initial_rows = len(df_lagged)
    # The target variable `target_congestion_label` will also have NaNs at the end of each camera group.
    # We drop all rows where any of the newly created columns (including target) are NaN.
    df_lagged.dropna(inplace=True)
    print(f"\nCreated lagged features. Dropped {initial_rows - len(df_lagged)} rows due to NaN values from lagging.")
    print("First 5 rows with lagged features:")
    print(df_lagged[['timestamp', 'camera_id', 'vehicle_count', 'congestion_label', 
                     'vehicle_count_lag_1', 'congestion_label_lag_1',
                     'vehicle_count_lag_2', 'congestion_label_lag_2',
                     'vehicle_count_lag_3', 'congestion_label_lag_3',
                     'target_congestion_label']].head())
    return df_lagged

def extract_time_features(df):
    """
    Extracts time-based features (hour, day of week, day of year) from the 'timestamp' column.
    
    Args:
        df (pd.DataFrame): The input DataFrame with a datetime 'timestamp' column.
        
    Returns:
        pd.DataFrame: The DataFrame with new time-based features.
    """
    df_time = df.copy()
    df_time['hour'] = df_time['timestamp'].dt.hour
    df_time['day_of_week'] = df_time['timestamp'].dt.dayofweek # Monday=0, Sunday=6
    df_time['day_of_year'] = df_time['timestamp'].dt.dayofyear
    print("\nExtracted time-based features (hour, day_of_week, day_of_year).")
    print(df_time[['timestamp', 'hour', 'day_of_week', 'day_of_year']].head())
    return df_time

def split_data_time_series(df, test_size=0.2):
    """
    Splits the data into training and testing sets based on time.
    
    Args:
        df (pd.DataFrame): The preprocessed DataFrame.
        test_size (float): The proportion of the dataset to include in the test split.
        
    Returns:
        tuple: X_train, X_test, y_train, y_test
    """
    # Ensure data is sorted by timestamp (already done, but good to be explicit)
    df = df.sort_values(by='timestamp').reset_index(drop=True)
    
    split_index = int(len(df) * (1 - test_size))
    
    train_df = df.iloc[:split_index]
    test_df = df.iloc[split_index:]
    
    # Define features and target
    features = [
        'camera_id',
        'vehicle_count_lag_1', 'congestion_label_lag_1',
        'vehicle_count_lag_2', 'congestion_label_lag_2',
        'vehicle_count_lag_3', 'congestion_label_lag_3',
        'hour', 'day_of_week', 'day_of_year'
    ]
    target = 'target_congestion_label'
    
    X_train = train_df[features]
    y_train = train_df[target]
    X_test = test_df[features]
    y_test = test_df[target]
    
    print(f"\nData split into training and testing sets:")
    print(f"Training set shape: X_train={X_train.shape}, y_train={y_train.shape}")
    print(f"Testing set shape: X_test={X_test.shape}, y_test={y_test.shape}")
    
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    DATA_FILE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'processed_data_2023.csv')
    df = load_data(DATA_FILE_PATH)
    if df is not None:
        df = add_congestion_label(df)
        df = create_lagged_features(df)
        df = extract_time_features(df)
        
        X_train, X_test, y_train, y_test = split_data_time_series(df)
        
        print("\nPreprocessing complete. Data is ready for model training.")
    else:
        print("\nFailed to load data. Exiting.")
