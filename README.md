# Carbon-Aware Microgrid Dispatch Framework

LSTM load forecasting + Pyomo MILP battery dispatch optimizing explicitly for **carbon emissions instead of cost**, evaluated on real hourly CAISO grid data (June 2023 – June 2025).

## Why I built this

This repository was built following the Cohere Labs ML Summer School as background work and baseline experimentation for an upcoming NeurIPS Climate Change AI (CCAI) workshop submission (*From Cost to Carbon: LSTM-Forecasted MILP Dispatch on Real CAISO Fuel-Mix Data*).

While the broader research direction explores Graph Neural Networks (GNNs) for spatial load forecasting, this project establishes a complete, real-data pipeline to evaluate a core question: does scheduling a battery purely against time-varying grid carbon intensity ($CI_t$) produce a measurably lower-emission dispatch schedule than standard cost minimization under identical operational constraints?

Initial optimization runs at full CAISO system scale (tens of thousands of MW) yielded ~0% emissions reduction because a 20 MW battery cannot alter system-wide demand. Scaling demand to a representative microgrid size (battery rating to peak load ratio $\approx 0.42$) revealed the carbon-shifting effect clearly. Evaluating across 722 independent 24-hour windows demonstrated that carbon-aware dispatch consistently outperforms flat-cost dispatch, with the deepest savings occurring during spring solar troughs.

## Pipeline

1. `S1_fetch_ci.py` — Fetches hourly CAISO fuel mix data via `gridstatus` (2023–2025) and calculates carbon intensity $CI_t$ using published IPCC AR5 and US EPA eGRID emission factors.
2. `S2_preprocessing.py` — Cleans raw data, handles timestamp alignment, applies cyclical sine/cosine time encodings (hour, day of week, month), and merges $CI_t$.
3. `S3_lstm_forecast.py` — PyTorch LSTM load forecaster benchmarked against persistence ($t-1$) and seasonal-naive ($t-168$) baselines.
4. `S4_milp_dispatch.py` — Pyomo MILP optimizer minimizing $\sum CI_t \cdot p_{\text{grid}}(t)$ vs. a flat-cost baseline across 722 non-overlapping 24h windows, including battery-to-load scale sensitivity checks.
5. `S5_plots_and_metrics.py` — Generates forecast comparison plots, state-of-charge profiles, multi-window reduction distribution plots, and summary metric tables.

## Methodology

- **Cyclical Time Features**: Encoded using sine/cosine transformations ($\sin(2\pi \cdot t / T)$, $\cos(2\pi \cdot t / T)$) so adjacent hours across midnight remain continuous in feature space.
- **Carbon Intensity Signal**: Calculated from real fuel mix generation:
$$CI_t = \frac{\sum_i \text{MW}_i(t) \cdot \text{EF}_i}{\sum_i \text{MW}_i(t)} \quad (\text{gCO}_2/\text{kWh})$$
- **Dispatch Formulation**: Formulated in Pyomo and solved via GLPK, an open-source MILP solver chosen for problems of this size (24h horizon, single battery); a commercial solver (Gurobi/HiGHS) would be the natural upgrade for larger rolling-horizon or multi-battery formulations. Minimizes total emissions ($\min \sum_t CI_t \cdot p_{\text{grid}}(t)$) subject to power balance, SOC state transition dynamics ($\eta = 0.95$), charge/discharge limits (20 MW / 100 MWh battery), binary non-simultaneous charge/discharge constraints, and terminal SOC balance.
- **Scale Anchor**: Demand and solar generation are scaled down by a factor of 0.001 (`MICROGRID_SCALE = 0.001`) to yield a realistic battery-to-peak-demand ratio of 0.42 (20 MW battery serving a 47.3 MW peak load).

## Results

### 1. Representative 24-Hour Window Performance

Evaluated on held-out test data for a representative 24-hour window (Battery-to-Peak Ratio $= 0.42$):

| Metric                                            | Value      |
| ------------------------------------------------- | ---------- |
| LSTM RMSE (MW)                                    | 746.25     |
| LSTM MAE (MW)                                     | 573.36     |
| LSTM $R^2$                                        | 0.9634     |
| Naive Persistence RMSE (MW)                       | 1205.02    |
| Seasonal Naive RMSE ($t-168$, MW)                 | 2479.40    |
| Carbon-Aware Dispatch Emissions ($\text{gCO}_2$)  | 66,612.6   |
| Flat-Cost Dispatch Emissions ($\text{gCO}_2$)     | 81,440.2   |
| **Emissions Reduction vs. Flat-Cost Baseline**    | **18.21%** |

### 2. Robustness Across 722 Independent Windows (June 2023 – June 2025)

Across 722 non-overlapping 24-hour windows:

- **Mean Reduction**: **10.80%** ($\pm 6.13\%$)
- **Median Reduction**: **9.39%** (Range: 0.44% – 34.13%)
- **Seasonal Distribution**: Monthly mean reduction ranges from **5.22%** in December to **20.21%** in May. Achievable reductions concentrate in spring (14–20%) when CAISO's solar-driven midday carbon intensity trough is deepest (~85–100 $\text{gCO}_2/\text{kWh}$).

### 3. Battery-to-Load Ratio Sensitivity

Sweeping demand/solar scale factors while holding battery specifications fixed (20 MW / 100 MWh):

| Scale Factor | Peak Load (MW) | Battery : Peak Ratio | Reduction (%) |
| ------------ | --------------- | --------------------- | -------------- |
| 1.0000       | 47,325.4        | 0.00                   | 0.02%          |
| 0.0100       | 473.3           | 0.04                   | 1.72%          |
| 0.0020       | 94.7            | 0.21                   | 8.82%          |
| **0.0010**   | **47.3**        | **0.42**               | **18.21%**     |
| 0.0005       | 23.7            | 0.85                   | 35.62%         |
| 0.0001       | 4.7             | 4.23                   | 53.99%         |

![Forecast vs Actual](results/forecast_vs_actual.png)
![Dispatch Comparison](results/dispatch_comparison.png)
![Dispatch Profile](results/dispatch_profile.png)
![Reduction Distribution](results/reduction_distribution.png)

## Limitations

- **Perfect Foresight**: The MILP assumes deterministic 24-hour foresight; real-world deployment requires rolling horizon optimization under LSTM forecast uncertainty.
- **Average vs. Marginal Intensity**: Uses average grid carbon intensity ($CI_t$) derived from published fuel mix rather than marginal operating emissions rate (MOER).

## Next Steps

Replace the LSTM forecaster with a Graph Neural Network (GNN) to capture spatial dependencies across CAISO sub-regions ahead of the full paper submission.

## Data sources

- CAISO OASIS via [`gridstatus`](https://github.com/gridstatus/gridstatus) (hourly generation mix, June 2023 – June 2025)
- Emission factors: IPCC AR5 WG3 Annex III (2014) and US EPA eGRID

## Setup

```bash
pip install -r requirements.txt

python S1_fetch_ci.py
python S2_preprocessing.py
python S3_lstm_forecast.py
python S4_milp_dispatch.py
python S5_plots_and_metrics.py
```

Full pipeline runtime on a standard CPU-only machine is on the order of minutes for preprocessing/dispatch and depends on LSTM training epochs for `S3`. Each stage writes intermediate artifacts consumed by the next, so stages can be re-run independently once upstream outputs exist.

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
