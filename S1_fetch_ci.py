import gridstatus
import pandas as pd
import numpy as np

caiso = gridstatus.CAISO()


EMISSION_FACTORS = {
    "Solar": 41,
    "Wind": 11,
    "Geothermal": 38,
    "Biomass": 230,
    "Biogas": 230,
    "Small hydro": 24,
    "Large Hydro": 24,
    "Nuclear": 12,
    "Natural Gas": 490,
    "Coal": 820,
    "Batteries": 0,
    "Imports": 300,
    "Other": 490,
}  # Emission factors (gCO2eq/kWh) - IPCC AR5 WG3 / US EPA eGRID



def fetch_caiso_fuel_mix(start_date: str, end_date: str):
    df = caiso.get_fuel_mix(start=start_date, end=end_date)
    df = df.set_index("Time").resample("1H").mean(numeric_only=True)
    return df

def compute_carbon_intensity(fuel_mix_df: pd.DataFrame):
    known_cols = [c for c in fuel_mix_df.columns if c in EMISSION_FACTORS]
    total_mw = fuel_mix_df[known_cols].sum(axis=1)
    weighted_emissions = sum(
        fuel_mix_df[c] * EMISSION_FACTORS[c] for c in known_cols
    )
    
    out = fuel_mix_df.copy()
    out["CI_gCO2_per_kWh"] = weighted_emissions / total_mw.replace(0, np.nan)
    return out

if __name__ == "__main__":
    
    print("Fetching CAISO fuel mix data...")
    fuel_mix = fetch_caiso_fuel_mix("2023-06-01", "2025-06-29")
    ci_df = compute_carbon_intensity(fuel_mix)
    
    ci_df.to_csv("caiso_ci_hourly.csv")
    print("Saved caiso_ci_hourly.csv successfully!")
    print(ci_df[["CI_gCO2_per_kWh"]].describe())