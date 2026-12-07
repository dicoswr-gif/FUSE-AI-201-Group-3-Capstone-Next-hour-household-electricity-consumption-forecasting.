import numpy as np
import pandas as pd
# Feature engineering
def create_features(hourly_df):
    data = hourly_df.copy()

    # Target: next-hour active power
    data["target_next_hour_gap"] = data["Global_active_power"].shift(-1)

    # Lag features
    for lag in [1, 2, 3, 6, 12, 24, 48, 168]:
        data[f"gap_lag_{lag}"] = data["Global_active_power"].shift(lag)

    # Rolling features
    for win in [3, 6, 12, 24, 168]:
        data[f"gap_roll_mean_{win}"] = data["Global_active_power"].rolling(win).mean()
        data[f"gap_roll_std_{win}"] = data["Global_active_power"].rolling(win).std()

    # Trend features
    data["gap_diff_1"] = data["Global_active_power"] - data["gap_lag_1"]
    data["gap_diff_24"] = data["Global_active_power"] - data["gap_lag_24"]

    # Calendar features
    data["hour"] = data.index.hour
    data["dayofweek"] = data.index.dayofweek
    data["is_weekend"] = (data.index.dayofweek >= 5).astype(int)
    data["month"] = data.index.month
    data["dayofyear"] = data.index.dayofyear

    # Cyclic encodings
    data["hour_sin"] = np.sin(2*np.pi*data["hour"]/24)
    data["hour_cos"] = np.cos(2*np.pi*data["hour"]/24)
    data["dow_sin"] = np.sin(2*np.pi*data["dayofweek"]/7)
    data["dow_cos"] = np.cos(2*np.pi*data["dayofweek"]/7)
    data["month_sin"] = np.sin(2*np.pi*data["month"]/12)
    data["month_cos"] = np.cos(2*np.pi*data["month"]/12)

    return data

