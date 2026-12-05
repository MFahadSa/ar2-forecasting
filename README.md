# AR(2) simulation, forecasting and stress tests

Additional assignment for **ISM-E1005 Forecasting Methods in Business Analytics** (Aalto University, 2026), by Muhammad Fahad.

The project simulates a stationary AR(2) process, fits it, makes one-step forecasts with 90% prediction intervals, and uses Monte Carlo experiments to show when the method fails.

## Model

x_t = 0.5 x_{t-1} + 0.3 x_{t-2} + e_t,  e_t ~ IID N(0, 1)

110 simulated points (after a 500-point burn-in): t = 1–100 for training, t = 101–110 for testing. No external data is used.

## Contents

| Path | What it is |
| --- | --- |
| `report.tex` | LaTeX report (Aalto template). Needs the logo `image-removebg-preview.png` next to it to compile. |
| `report.pdf` | Compiled report |
| `code/ar2_assignment.py` | Parts 1–4: simulate, fit, forecast, prediction intervals (seed 2026) |
| `code/experiments.py` | Part 5: stress tests, 2,000 Monte Carlo repetitions each (seed 7) |
| `code/build_report.py` | Builds `report.pdf` from the results |
| `figures/` | Figures used in the report |

## Reproduce

```bash
pip install numpy scipy statsmodels matplotlib
cd code
mkdir -p figs
python3 ar2_assignment.py   # writes results_main.json and figs/fig1-2
python3 experiments.py      # writes results_experiments.json and figs/fig3-4
```

Fixed seeds make every number in the report reproducible.

## Key results

- Estimates: phi1 = 0.604, phi2 = 0.186 (true 0.5, 0.3); both inside their 95% confidence intervals.
- One-step forecast RMSE 0.91 on the test set (noise level 1.0); 8 of 10 values inside the 90% intervals.
- Stress tests: small training sets give biased coefficients and over-confident intervals; small test sets make accuracy estimates unreliable; too many lags over-fit; outliers flatten the AR coefficients and inflate the intervals.
