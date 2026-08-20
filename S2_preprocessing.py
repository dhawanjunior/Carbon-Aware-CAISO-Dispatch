import pandas as pd
import numpy as np 

def preprocess(raw_csv_path: str, ci_csv_path: str):

  df = pd.read_csv(raw_csv_path)
  ci_df = pd.read_csv(ci_csv_path)

  df.columns = df.columns.str.strip()

  df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce', utc=True)
  df['Consumption_MW'] = pd.to_numeric(df['Consumption_MW'], errors='coerce')
  df['Solar_MW'] = pd.to_numeric(df['Solar_MW'], errors='coerce')

  df['Solar_MW'] = df['Solar_MW'].clip(lower=0)
  df['Consumption_MW'] = df['Consumption_MW'].clip(lower=0)
  df.drop_duplicates(subset=['Timestamp'], inplace=True)
  df = df.sort_values('Timestamp').reset_index(drop=True).dropna()

  df['hour'] = df['Timestamp'].dt.hour
  df['dayofweek'] = df['Timestamp'].dt.dayofweek
  df['month'] = df['Timestamp'].dt.month

  df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
  df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
  df['dow_sin'] = np.sin(2 * np.pi * df['dayofweek'] / 7)
  df['dow_cos'] = np.cos(2 * np.pi * df['dayofweek'] / 7)
  df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
  df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

  ci_df = ci_df.reset_index().rename(columns={"Time": "Timestamp"})
  ci_df['Timestamp'] = pd.to_datetime(ci_df['Timestamp'], errors='coerce', utc=True)

  merged_df = pd.merge_asof(
        df.sort_values('Timestamp'),
        ci_df[['Timestamp', 'CI_gCO2_per_kWh']].sort_values('Timestamp'),
        on='Timestamp',
        direction='nearest',
        tolerance=pd.Timedelta('1H')
    )

  merged_df.dropna(subset=['CI_gCO2_per_kWh'], inplace=True)
  return merged_df

FEATURE_COLS = ['Consumption_MW', 'Solar_MW', 'hour_sin', 'hour_cos',
                'dow_sin', 'dow_cos', 'month_sin', 'month_cos']


df = preprocess('/content/caiso_consumption_solar_only.csv','/content/caiso_ci_hourly.csv')
df.to_csv("merged_dataset.csv", index=False)
