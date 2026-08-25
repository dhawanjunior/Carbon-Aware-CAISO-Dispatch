import os

import pandas as pd
import matplotlib.pyplot as plt

from S2_preprocessing import run as run_preprocessing, OUTPUT_DIR
from S3_lstm_forecast import run as run_lstm_forecast
from S4_milp_dispatch import (
    build_and_solve, flat_cost_baseline, run as run_milp_dispatch,
    T, SCALE, MULTI_WINDOW_CSV,
)


def plot_forecast(y_test_real, lstm_real, sample_hours=100,
                   save_path=os.path.join(OUTPUT_DIR, "forecast_vs_actual.png")):
    plt.figure(figsize=(10, 5))
    plt.plot(y_test_real[:sample_hours], label="Actual Load (MW)", linewidth=1.5, color="#1f77b4")
    plt.plot(lstm_real[:sample_hours], label="LSTM Prediction (MW)", linewidth=1.5, linestyle="--", color="#ff7f0e")
    plt.xlabel("Hour"); plt.ylabel("Load (MW)")
    plt.title("LSTM Forecast vs Actual — CAISO Load")
    plt.legend(); plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.show()


def plot_dispatch(carbon_aware, naive, CI, T=24,
                   save_path=os.path.join(OUTPUT_DIR, "dispatch_comparison.png")):
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)

    axes[0].plot(range(T), [CI[t] for t in range(T)], color="#2ca02c", marker="o", linewidth=1.5)
    axes[0].set_ylabel("CI_t (gCO2/kWh)"); axes[0].set_title("Real CAISO Carbon Intensity Signal")
    axes[0].grid(True, linestyle=":", alpha=0.6)

    axes[1].plot(range(T), carbon_aware["grid"], label="Carbon-Aware Grid Draw", marker="o", color="#1f77b4")
    axes[1].plot(range(T), naive["grid"], label="Naive (Flat-Cost) Grid Draw", marker="x", linestyle="--", color="#d62728")
    axes[1].set_ylabel("Grid Import (MW)"); axes[1].legend()
    axes[1].set_title("Grid Draw: Carbon-Aware vs. Naive Dispatch"); axes[1].grid(True, linestyle=":", alpha=0.6)

    axes[2].plot(range(T), carbon_aware["soc"], label="Carbon-Aware SOC", marker="o", color="#1f77b4")
    axes[2].plot(range(T), naive["soc"], label="Naive SOC", marker="x", linestyle="--", color="#d62728")
    axes[2].set_ylabel("Battery SOC (MWh)"); axes[2].set_xlabel("Hour"); axes[2].legend()
    axes[2].set_title("Battery State of Charge Dynamics"); axes[2].grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.show()


def plot_dispatch_profile(demand, solar, CI, ca_result, naive_result, T=24,
                           save_path=os.path.join(OUTPUT_DIR, "dispatch_profile.png")):
    hours = list(range(T))
    fig, ax1 = plt.subplots(figsize=(7, 3.5), dpi=300)

    charge = ca_result["charge"]; discharge = ca_result["discharge"]
    net_power = [c - d for c, d in zip(charge, discharge)]
    colors = ["#2E7D32" if p >= 0 else "#C62828" for p in net_power]
    ax1.bar(hours, net_power, color=colors, alpha=0.55, width=0.8, label="Charge (+) / Discharge (−)", zorder=2)
    ax1.set_xlabel("Hour"); ax1.set_ylabel("Battery Power (MW)")
    ax1.axhline(0, color="black", linewidth=0.6); ax1.set_xticks(range(0, T, 2))

    ax2 = ax1.twinx()
    ax2.plot(hours, ca_result["soc"], color="#1565C0", linewidth=2.0, marker="o", markersize=3, label="Carbon-Aware SOC", zorder=3)
    ax2.plot(hours, naive_result["soc"], color="#616161", linewidth=1.4, linestyle="--", marker="s", markersize=2.5,
             label="Flat-Cost SOC", zorder=3)
    ax2.set_ylabel("State of Charge (MWh)"); ax2.set_ylim(-5, 110)

    ax3 = ax1.twinx()
    ax3.spines["right"].set_position(("axes", 1.18))
    ax3.plot(hours, [CI[t] for t in hours], color="#E65100", linewidth=1.6, linestyle=":", label="Carbon Intensity (CI)", zorder=1)
    ax3.set_ylabel("CI (gCO₂/kWh)", color="#E65100"); ax3.tick_params(axis="y", colors="#E65100")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    lines3, labels3 = ax3.get_legend_handles_labels()
    ax1.legend(lines1 + lines2 + lines3, labels1 + labels2 + labels3,
               loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=8, frameon=False)

    ax1.set_title("Carbon-Aware Dispatch: Charges During Low-CI Trough, Discharges During High-CI Peaks", fontsize=10)
    fig.tight_layout(); fig.savefig(save_path, bbox_inches="tight", dpi=300)
    print(f"Saved figure to {save_path}"); plt.show(); plt.close(fig)


def build_metrics_table(results_df, carbon_aware_emissions, naive_emissions):
    reduction_pct = (
        100 * (naive_emissions - carbon_aware_emissions) / naive_emissions if naive_emissions > 0 else 0.0
    )
    lstm_row = results_df.loc["PyTorch LSTM"]
    persistence_row = results_df.loc["Persistence (t-1)"]
    rows = [
        {"Metric": "LSTM RMSE (MW)", "Value": round(lstm_row["RMSE"], 2)},
        {"Metric": "LSTM MAE (MW)", "Value": round(lstm_row["MAE"], 2)},
        {"Metric": "LSTM R²", "Value": round(lstm_row["R2"], 4)},
        {"Metric": "Persistence baseline RMSE (MW)", "Value": round(persistence_row["RMSE"], 2)},
        {"Metric": "Carbon-aware dispatch emissions (gCO2)", "Value": round(carbon_aware_emissions, 1)},
        {"Metric": "Naive dispatch emissions (gCO2)", "Value": round(naive_emissions, 1)},
        {"Metric": "Emissions reduction vs naive (%)", "Value": round(reduction_pct, 2)},
    ]
    return pd.DataFrame(rows)


def plot_reduction_distribution(csv_path=MULTI_WINDOW_CSV,
                                 save_path=os.path.join(OUTPUT_DIR, "reduction_distribution.png")):
    results_df = pd.read_csv(csv_path, parse_dates=["window_start"])
    reduction = results_df["reduction_pct"]
    mean_r, median_r, std_r = reduction.mean(), reduction.median(), reduction.std()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].hist(reduction, bins=40, color="#4C72B0", edgecolor="white")
    axes[0].axvline(mean_r, color="#d62728", linestyle="--", linewidth=1.6, label=f"Mean = {mean_r:.2f}%")
    axes[0].axvline(median_r, color="black", linestyle=":", linewidth=1.4, label=f"Median = {median_r:.2f}%")
    axes[0].set_xlabel("Emissions Reduction (%)"); axes[0].set_ylabel("Number of 24-hour windows")
    axes[0].set_title(f"Distribution of Reduction Across {len(results_df)} Windows\n(std = {std_r:.2f}%)")
    axes[0].legend(); axes[0].grid(True, linestyle=":", alpha=0.5)

    month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    months = results_df["window_start"].dt.strftime("%b")
    box_data = [reduction[months == m].values for m in month_order]

    bp = axes[1].boxplot(box_data, labels=month_order, patch_artist=True, medianprops=dict(color="#d62728"))
    for patch in bp["boxes"]:
        patch.set_facecolor("#8FBF8F"); patch.set_alpha(0.7)
    axes[1].set_ylabel("Emissions Reduction (%)")
    axes[1].set_title("Reduction by Calendar Month\n(spring: deeper solar-driven CI trough)")
    axes[1].grid(True, linestyle=":", alpha=0.5, axis="y")

    plt.tight_layout(); fig.savefig(save_path, dpi=150)
    print(f"Saved figure to {save_path}"); plt.show(); plt.close(fig)
    return results_df


def run(df: pd.DataFrame = None, results_df: pd.DataFrame = None, forecast: dict = None):
    if df is None:
        df = run_preprocessing()
    if results_df is None or forecast is None:
        results_df, forecast = run_lstm_forecast(df)

    plot_forecast(forecast["y_test_real"], forecast["lstm_real"])

    # Last 24h window in the dataset, via the S4 functions
    demand = {t: float(df["Consumption_MW"].values[-T + t]) * SCALE for t in range(T)}
    solar = {t: float(df["Solar_MW"].values[-T + t]) * SCALE for t in range(T)}
    CI = {t: float(df["CI_gCO2_per_kWh"].values[-T + t]) for t in range(T)}

    carbon_aware = build_and_solve(demand, solar, CI, T=T)
    naive = flat_cost_baseline(demand, solar, T=T)
    naive_actual_emissions = sum(CI[t] * naive["grid"][t] for t in range(T))

    dispatch_df = pd.DataFrame({
        "Hour": list(range(T)),
        "Demand_MW": [round(demand[t], 3) for t in range(T)],
        "Solar_MW": [round(solar[t], 3) for t in range(T)],
        "CI_gCO2_kWh": [round(CI[t], 1) for t in range(T)],
        "CA_Grid_MW": [round(x, 3) for x in carbon_aware["grid"]],
        "CA_Charge_MW": [round(x, 3) for x in carbon_aware["charge"]],
        "CA_Discharge_MW": [round(x, 3) for x in carbon_aware["discharge"]],
        "CA_SOC_MWh": [round(x, 3) for x in carbon_aware["soc"]],
        "Naive_Grid_MW": [round(x, 3) for x in naive["grid"]],
        "Naive_Charge_MW": [round(x, 3) for x in naive["charge"]],
        "Naive_Discharge_MW": [round(x, 3) for x in naive["discharge"]],
        "Naive_SOC_MWh": [round(x, 3) for x in naive["soc"]],
    })
    print("=" * 135)
    print(f"DISPATCH PROFILE AT SCALE = {SCALE} (24-Hour Horizon)")
    print("=" * 135)
    print(dispatch_df.to_string(index=False))
    print("=" * 135)
    dispatch_df.to_csv(os.path.join(OUTPUT_DIR, "dispatch_profile_last24h.csv"), index=False)

    plot_dispatch(carbon_aware, naive, CI, T=T)
    plot_dispatch_profile(demand, solar, CI, carbon_aware, naive, T=T)

    metrics_df = build_metrics_table(results_df, carbon_aware["total_emissions_gCO2"], naive_actual_emissions)
    metrics_df.to_csv(os.path.join(OUTPUT_DIR, "metrics_table.csv"), index=False)
    print("\n--- Summary Performance Table ---")
    print(metrics_df.to_string(index=False))

    if not os.path.exists(MULTI_WINDOW_CSV):
        run_milp_dispatch(df)
    plot_reduction_distribution()

    return metrics_df


if __name__ == "__main__":
    run()