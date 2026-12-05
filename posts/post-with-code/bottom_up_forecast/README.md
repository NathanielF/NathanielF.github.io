# Bayesian structural MRR roll-up

Code behind `bottom_up_forecast.qmd`. It has its own conda environment,
separate from the rest of the site.

## Environment

```bash
mamba env create -f environment.yml
~/mambaforge/envs/mrr_rollup/bin/python -m ipykernel install --user --name mrr_rollup
```

The post's front matter uses `jupyter: mrr_rollup`.

## Running

```bash
PY=~/mambaforge/envs/mrr_rollup/bin/python
$PY -m pytest tests -q              # fast checks, no MCMC
$PY run_backtest.py                 # 4 MCMC fits -> outputs/backtest_*.csv
$PY run_scenario.py                 # 1 MCMC fit + seed study -> outputs/scenario_*.csv
quarto render bottom_up_forecast.qmd
```

The post fits the main model once and caches the posterior at
`outputs/idata_cutoff36.nc`. Delete that file to refit.

## Layout

| file | role |
|---|---|
| `mrr_rollup/simulate.py` | synthetic funnel, pricing shift, cohort book, MRR actuals |
| `mrr_rollup/data.py` | censored arrays and book state at a cutoff month |
| `mrr_rollup/model.py` | PyMC model: conversion, monetization and retention blocks; diagnostics |
| `mrr_rollup/rollup.py` | posterior forward simulation; waterfall reconciliation |
| `mrr_rollup/baseline.py` | trailing-average spreadsheet heuristic |
| `mrr_rollup/metrics.py` | CRPS, coverage, WAPE, MAPE (NumPy ports of `numpyro_forecast`) |
| `mrr_rollup/backtest.py` | rolling-origin evaluation |
| `mrr_rollup/export.py` | Pigment tables: drivers, waterfall quantiles, reconciled scenarios |
| `mrr_rollup/scenario.py` | the '2026 squeeze' miss-against-plan scenario and seed study |
| `mrr_rollup/attribution.py` | interventions (parameter or funnel overrides) and Shapley plan-to-actual bridge |
