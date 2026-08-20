# Carbon-Aware Microgrid Dispatch (CAISO)

LSTM-based load forecasting + MILP battery dispatch optimization that minimizes
carbon emissions (not cost) using **real, hourly CAISO grid data**.

## Pipeline

1. `01_fetch_ci.py` — pulls real CAISO fuel mix (`gridstatus` → CAISO OASIS) and
   computes hourly carbon intensity CI_t from published emission factors
   (IPCC AR5 WG3 Annex III / US EPA eGRID).
2. `02_preprocessing.py` — cleans load/solar data, adds cyclical time encoding,
   merges in real CI_t by timestamp.
3. `03_lstm_forecast.py` — PyTorch LSTM forecasts next-hour load; benchmarked
   against a naive persistence baseline.
4. `04_milp_dispatch.py` — Pyomo MILP dispatches a battery to minimize
   `sum(CI_t * grid_import_t)`, compared against a flat-cost (carbon-blind)
   dispatch baseline.
5. `05_plots_and_metrics.py` — generates the forecast plot, dispatch comparison
   plot, and metrics table below.

## Methodology

**Cyclical time encoding** — for `v` in {hour, day-of-week, month} with period `P`:

    v_sin = sin(2π·v / P),  v_cos = cos(2π·v / P)

**Carbon intensity** — from real fuel mix, source `i` with emission factor `EF_i`:

    CI_t = Σ MW_i(t)·EF_i  /  Σ MW_i(t)      [gCO2/kWh]

**MILP objective** (the core idea): minimize emissions indirectly through grid
purchase decisions weighted by carbon intensity, not through flat cost:

    min  Σ_t  CI_t · p_grid(t)

subject to power balance, battery SOC dynamics, and charge/discharge limits
(see `04_milp_dispatch.py` for full constraint set).

## Results

*(fill in after running the pipeline on your date range)*

| Metric | Value |
|---|---|
| LSTM RMSE (MW) | — |
| LSTM MAE (MW) | — |
| LSTM R² | — |
| Naive persistence RMSE (MW) | — |
| Carbon-aware dispatch emissions (gCO2) | — |
| Naive (flat-cost) dispatch emissions (gCO2) | — |
| Emissions reduction vs. naive | — % |

![Forecast vs Actual](results/forecast_vs_actual.png)
![Dispatch Comparison](results/dispatch_comparison.png)

## Data sources

- Fuel mix / carbon intensity: [CAISO OASIS](https://www.caiso.com) via
  [`gridstatus`](https://github.com/kmax12/gridstatus)
- Emission factors: IPCC AR5 WG3 Annex III (2014); US EPA eGRID

## Setup

```bash
pip install -r requirements.txt
python 01_fetch_ci.py       # requires open internet — run locally or in Colab
python 02_preprocessing.py
python 03_lstm_forecast.py
python 04_milp_dispatch.py
python 05_plots_and_metrics.py
```
