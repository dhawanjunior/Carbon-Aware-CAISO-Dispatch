import os

import pandas as pd
from pyomo.environ import (
    ConcreteModel, RangeSet, Param, Var, Constraint, Objective,
    NonNegativeReals, Binary, SolverFactory, TerminationCondition,
    minimize, value,
)

from S2_preprocessing import run as run_preprocessing, OUTPUT_DIR

T = 24
SCALE = 0.0010
MULTI_WINDOW_CSV = os.path.join(OUTPUT_DIR, "multi_window_dispatch_results.csv")


def build_and_solve(
    demand: dict, solar: dict, CI: dict, T: int = 24,
    SOC_MAX=100, CHARGE_MAX=20, DISCHARGE_MAX=20, ETA=0.95, initial_soc=50,
):
    M = ConcreteModel()
    M.T = RangeSet(0, T - 1)

    M.demand = Param(M.T, initialize=demand)
    M.solar = Param(M.T, initialize=solar)
    M.CI = Param(M.T, initialize=CI)

    M.grid = Var(M.T, domain=NonNegativeReals)
    M.charge = Var(M.T, domain=NonNegativeReals)
    M.discharge = Var(M.T, domain=NonNegativeReals)
    M.soc = Var(M.T, domain=NonNegativeReals)
    M.u = Var(M.T, domain=Binary)

    def power_balance(M, t):
        return M.grid[t] + M.solar[t] + M.discharge[t] >= M.demand[t] + M.charge[t]
    M.balance = Constraint(M.T, rule=power_balance)

    def soc_rule(M, t):
        if t == 0:
            return M.soc[t] == initial_soc
        return M.soc[t] == M.soc[t - 1] + ETA * M.charge[t] - (1 / ETA) * M.discharge[t]
    M.soc_constraint = Constraint(M.T, rule=soc_rule)

    M.soc_max = Constraint(M.T, rule=lambda M, t: M.soc[t] <= SOC_MAX)
    M.soc_min = Constraint(M.T, rule=lambda M, t: M.soc[t] >= 0)
    M.charge_limit = Constraint(M.T, rule=lambda M, t: M.charge[t] <= CHARGE_MAX)
    M.discharge_limit = Constraint(M.T, rule=lambda M, t: M.discharge[t] <= DISCHARGE_MAX)
    M.charge_logic = Constraint(M.T, rule=lambda M, t: M.charge[t] <= CHARGE_MAX * M.u[t])
    M.discharge_logic = Constraint(M.T, rule=lambda M, t: M.discharge[t] <= DISCHARGE_MAX * (1 - M.u[t]))
    M.terminal_soc = Constraint(rule=lambda M: M.soc[T - 1] >= initial_soc)

    def carbon_rule(M):
        return sum(M.CI[t] * M.grid[t] for t in M.T)
    M.obj = Objective(rule=carbon_rule, sense=minimize)

    solver = SolverFactory("glpk")
    result = solver.solve(M, tee=False)

    if result.solver.termination_condition != TerminationCondition.optimal:
        raise RuntimeError(f"Solve failed: {result.solver.termination_condition}")

    return {
        "grid": [value(M.grid[t]) for t in M.T],
        "charge": [value(M.charge[t]) for t in M.T],
        "discharge": [value(M.discharge[t]) for t in M.T],
        "soc": [value(M.soc[t]) for t in M.T],
        "total_emissions_gCO2": sum(CI[t] * value(M.grid[t]) for t in M.T),
    }


def flat_cost_baseline(demand: dict, solar: dict, T: int = 24, **kwargs):
    flat_price = {t: 1.0 for t in range(T)}
    return build_and_solve(demand, solar, flat_price, T=T, **kwargs)


def get_valid_windows(df: pd.DataFrame, T: int = 24):
    ts = pd.to_datetime(df["Timestamp"])
    n = len(df)
    windows, skipped = [], 0
    for start in range(0, n - T + 1, T):
        chunk = df.iloc[start : start + T]
        deltas = ts.iloc[start : start + T].diff().dropna()
        if (deltas == pd.Timedelta(hours=1)).all():
            windows.append(chunk)
        else:
            skipped += 1
    print(f"Found {len(windows)} clean {T}-hour windows (skipped {skipped} with a timestamp gap).")
    return windows


def evaluate_window(chunk: pd.DataFrame, scale: float, T: int = 24):
    demand = {t: float(chunk["Consumption_MW"].values[t]) * scale for t in range(T)}
    solar = {t: float(chunk["Solar_MW"].values[t]) * scale for t in range(T)}
    CI = {t: float(chunk["CI_gCO2_per_kWh"].values[t]) for t in range(T)}

    carbon_aware = build_and_solve(demand, solar, CI, T=T)
    naive = flat_cost_baseline(demand, solar, T=T)

    naive_actual_emissions = sum(CI[t] * naive["grid"][t] for t in range(T))
    ca_emissions = carbon_aware["total_emissions_gCO2"]
    reduction_pct = (
        100 * (naive_actual_emissions - ca_emissions) / naive_actual_emissions
        if naive_actual_emissions > 0 else 0.0
    )
    return {
        "window_start": chunk["Timestamp"].iloc[0],
        "naive_emissions_gCO2": naive_actual_emissions,
        "carbon_aware_emissions_gCO2": ca_emissions,
        "reduction_pct": reduction_pct,
    }


def battery_sizing_check(df: pd.DataFrame, battery_mw: float = 20.0):
    peak_load_raw = df["Consumption_MW"].max()
    scale_factors = [1.0, 0.5, 0.1, 0.05, 0.01, 0.005, 0.002, 0.001, 0.0005, 0.0002, 0.0001]
    print(f"Unscaled Peak Demand: {peak_load_raw:.2f} MW")
    print("=" * 82)
    print(f"{'Scale Factor':<12} | {'Peak Demand (MW)':<18} | {'Battery Rating (MW)':<20} | {'Battery-to-Peak Ratio':<22}")
    print("=" * 82)
    for scale in scale_factors:
        scaled_peak = peak_load_raw * scale
        ratio = battery_mw / scaled_peak if scaled_peak > 0 else 0
        print(f"{scale:<12.4f} | {scaled_peak:<18.2f} | {battery_mw:<20.1f} | {ratio:<22.2f}x")


def run(df: pd.DataFrame = None, T: int = T, scale: float = SCALE,
        multi_window_csv_path: str = MULTI_WINDOW_CSV) -> pd.DataFrame:
    if df is None:
        df = run_preprocessing()

    windows = get_valid_windows(df, T=T)

    window_results = []
    print("=" * 90)
    print(f"{'Window Start':<22} | {'Naive (gCO2)':<15} | {'Carbon-Aware (gCO2)':<20} | {'Reduction (%)':<12}")
    print("=" * 90)
    for chunk in windows:
        try:
            r = evaluate_window(chunk, scale=scale, T=T)
            window_results.append(r)
            print(f"{str(r['window_start']):<22} | {r['naive_emissions_gCO2']:<15.2f} | "
                  f"{r['carbon_aware_emissions_gCO2']:<20.2f} | {r['reduction_pct']:<12.2f}")
        except Exception as e:
            print(f"{str(chunk['Timestamp'].iloc[0]):<22} | Solve failed: {e}")
    print("=" * 90)

    window_results_df = pd.DataFrame(window_results)
    print(f"\nAcross {len(window_results_df)} windows at scale={scale}:")
    print(f"  Mean reduction:   {window_results_df['reduction_pct'].mean():.2f}%")
    print(f"  Std dev:          {window_results_df['reduction_pct'].std():.2f}%")
    print(f"  Min / Max:        {window_results_df['reduction_pct'].min():.2f}% / {window_results_df['reduction_pct'].max():.2f}%")

    window_results_df.to_csv(multi_window_csv_path, index=False)
    battery_sizing_check(df)
    return window_results_df


if __name__ == "__main__":
    run()