import numpy as np

# Shared by tune_model.py (training) and app.py (serving), so both compute the time features the same way.
def extract_cyclical_time_features(df):
    """
    Adds the time-based features from the 'timestamp' column, which must be in Singapore local time.
    """
    df_time = df.copy()
    df_time['hour'] = df_time['timestamp'].dt.hour
    df_time['day_of_week'] = df_time['timestamp'].dt.dayofweek

    df_time['hour_sin'] = np.sin(2 * np.pi * df_time['hour'] / 24)
    df_time['hour_cos'] = np.cos(2 * np.pi * df_time['hour'] / 24)
    df_time['day_of_week_sin'] = np.sin(2 * np.pi * df_time['day_of_week'] / 7)
    df_time['day_of_week_cos'] = np.cos(2 * np.pi * df_time['day_of_week'] / 7)

    df_time['day_of_year'] = df_time['timestamp'].dt.dayofyear
    return df_time
