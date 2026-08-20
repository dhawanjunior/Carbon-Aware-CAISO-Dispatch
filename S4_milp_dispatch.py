import pandas as pd
from pyomo.environ import (
    ConcreteModel, RangeSet, Param, Var, Constraint, Objective,
    NonNegativeReals, Binary, minimize, value
)
from pyomo.opt import SolverFactory, TerminationCondition

def build_and_solve(demand: dict, solar: dict, CI: dict, T: int = 24,
                    SOC_MAX=100, CHARGE_MAX=20, DISCHARGE_MAX=20, ETA=0.95,
                    initial_soc=50):
   
    M = ConcreteModel()
    M.T = RangeSet(0, T - 1)

    # Parameters
    M.demand = Param(M.T, initialize=demand)
    M.solar = Param(M.T, initialize=solar)
    M.CI = Param(M.T, initialize=CI)

    # Variables
    M.grid = Var(M.T, domain=NonNegativeReals)
    M.charge = Var(M.T, domain=NonNegativeReals)
    M.discharge = Var(M.T, domain=NonNegativeReals)
    M.soc = Var(M.T, domain=NonNegativeReals)
    M.u = Var(M.T, domain=Binary)

    #Power balance constraint
    def power_balance(M, t):
        return M.grid[t] + M.solar[t] + M.discharge[t] >= M.demand[t]
    M.balance = Constraint(M.T, rule=power_balance)

    #SOC state constraint
    def soc_rule(M, t):
        if t == 0:
            return M.soc[t] == initial_soc
        return M.soc[t] == M.soc[t-1] + ETA * M.charge[t] - (1 / ETA) * M.discharge[t]
    M.soc_constraint = Constraint(M.T, rule=soc_rule)

    M.soc_max = Constraint(M.T, rule=lambda M, t: M.soc[t] <= SOC_MAX)
    M.soc_min = Constraint(M.T, rule=lambda M, t: M.soc[t] >= 0)
    M.charge_limit = Constraint(M.T, rule=lambda M, t: M.charge[t] <= CHARGE_MAX)
    M.discharge_limit = Constraint(M.T, rule=lambda M, t: M.discharge[t] <= DISCHARGE_MAX)

    M.charge_logic = Constraint(M.T, rule=lambda M, t: M.charge[t] <= CHARGE_MAX * M.u[t])
    M.discharge_logic = Constraint(M.T, rule=lambda M, t: M.discharge[t] <= DISCHARGE_MAX * (1 - M.u[t]))

    
    def carbon_rule(M):  # Objective: Minimize cumulative carbon emissions
        return sum(M.CI[t] * M.grid[t] for t in M.T)
    M.obj = Objective(rule=carbon_rule, sense=minimize)

    solver = SolverFactory('glpk')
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

if __name__ == "__main__":
    df = pd.read_csv("merged_dataset.csv")
    T = 24

    MICROGRID_SCALE = 0.001  

    demand = {t: float(df['Consumption_MW'].values[-T + t]) * MICROGRID_SCALE for t in range(T)}
    solar = {t: float(df['Solar_MW'].values[-T + t]) * MICROGRID_SCALE for t in range(T)}
    CI = {t: float(df['CI_gCO2_per_kWh'].values[-T + t]) for t in range(T)}

    carbon_aware = build_and_solve(demand, solar, CI, T=T)
    naive = flat_cost_baseline(demand, solar, T=T)

    naive_actual_emissions = sum(CI[t] * naive["grid"][t] for t in range(T))
    reduction_pct = 100 * (naive_actual_emissions - carbon_aware["total_emissions_gCO2"]) / naive_actual_emissions

    print("--- Dispatch Comparison (24-Hour Horizon) ---")
    print(f"Carbon-Aware Dispatch Emissions: {carbon_aware['total_emissions_gCO2']:.1f} gCO2")
    print(f"Naive Flat-Cost Dispatch Emissions: {naive_actual_emissions:.1f} gCO2")
    print(f"Emissions Reduction Achieved: {reduction_pct:.2f}%")