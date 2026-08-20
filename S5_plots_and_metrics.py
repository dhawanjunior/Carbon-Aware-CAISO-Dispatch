import matplotlib.pyplot as plt
import pandas as pd
from S3_lstm_forecast import y_test_real, pred_real, metrics
from S4_milp_dispatch import carbon_aware, naive, CI, naive_actual_emissions

def plot_forecast(y_test_real, pred_real, sample_hours=100):
    plt.figure(figsize=(10, 5))
    plt.plot(y_test_real[:sample_hours], label='Actual Load (MW)', linewidth=1.5, color='#1f77b4')
    plt.plot(pred_real[:sample_hours], label='LSTM Prediction (MW)', linewidth=1.5, linestyle='--', color='#ff7f0e')
    plt.xlabel("Hour")
    plt.ylabel("Load (MW)")
    plt.title("LSTM Forecast vs Actual — CAISO Load")
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.savefig("forecast_vs_actual.png", dpi=150)
    plt.show()

def plot_dispatch(carbon_aware, naive, CI, T=24):
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)

    axes[0].plot(range(T), [CI[t] for t in range(T)], color='#2ca02c', marker='o', linewidth=1.5)
    axes[0].set_ylabel("CI_t (gCO2/kWh)")
    axes[0].set_title("Real CAISO Carbon Intensity Signal")
    axes[0].grid(True, linestyle=':', alpha=0.6)

    axes[1].plot(range(T), carbon_aware["grid"], label="Carbon-Aware Grid Draw", marker='o', color='#1f77b4')
    axes[1].plot(range(T), naive["grid"], label="Naive (Flat-Cost) Grid Draw", marker='x', linestyle='--', color='#d62728')
    axes[1].set_ylabel("Grid Import (MW)")
    axes[1].legend()
    axes[1].set_title("Grid Draw: Carbon-Aware vs. Naive Dispatch")
    axes[1].grid(True, linestyle=':', alpha=0.6)

    axes[2].plot(range(T), carbon_aware["soc"], label="Carbon-Aware SOC", marker='o', color='#1f77b4')
    axes[2].plot(range(T), naive["soc"], label="Naive SOC", marker='x', linestyle='--', color='#d62728')
    axes[2].set_ylabel("Battery SOC (MWh)")
    axes[2].set_xlabel("Hour")
    axes[2].legend()
    axes[2].set_title("Battery State of Charge Dynamics")
    axes[2].grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    plt.savefig("dispatch_comparison.png", dpi=150)
    plt.show()

def build_metrics_table(lstm_metrics, carbon_aware_emissions, naive_emissions):
    reduction_pct = 100 * (naive_emissions - carbon_aware_emissions) / naive_emissions
    rows = [
        {"Metric": "LSTM RMSE (MW)", "Value": round(lstm_metrics["rmse"], 2)},
        {"Metric": "LSTM MAE (MW)", "Value": round(lstm_metrics["mae"], 2)},
        {"Metric": "LSTM R²", "Value": round(lstm_metrics["r2"], 4)},
        {"Metric": "Naive persistence RMSE (MW)", "Value": round(lstm_metrics["baseline_rmse"], 2)},
        {"Metric": "Carbon-aware dispatch emissions (gCO2)", "Value": round(carbon_aware_emissions, 1)},
        {"Metric": "Naive dispatch emissions (gCO2)", "Value": round(naive_emissions, 1)},
        {"Metric": "Emissions reduction vs naive (%)", "Value": round(reduction_pct, 2)},
    ]
    return pd.DataFrame(rows)

plot_forecast(y_test_real, pred_real)

plot_dispatch(carbon_aware, naive, CI, T=24)

metrics_df = build_metrics_table(
    metrics, 
    carbon_aware["total_emissions_gCO2"], 
    naive_actual_emissions
)

metrics_df.to_csv("metrics_table.csv", index=False)
print("\n--- Summary Performance Table ---")
metrics_df