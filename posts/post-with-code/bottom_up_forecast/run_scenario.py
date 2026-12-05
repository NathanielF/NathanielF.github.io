"""The '2026 squeeze' scenario: one real fit plus a 30-seed oracle study.

Writes outputs/idata_squeeze36.nc and outputs/scenario_*.csv, which the post
reads. About 10 minutes for the fit, ~1 minute for the seed study.

    ~/mambaforge/envs/mrr_rollup/bin/python run_scenario.py
"""

from pathlib import Path

from mrr_rollup.backtest import funnel_plan, truth_waterfall
from mrr_rollup.baseline import heuristic_forecast
from mrr_rollup.data import prepare
from mrr_rollup.model import build_model, check_diagnostics, fit
from mrr_rollup.rollup import forecast
from mrr_rollup.scenario import bridge_frame, growth_plan, paths_frame, seed_study
from mrr_rollup.simulate import simulate, squeeze_config

OUT = Path(__file__).parent / "outputs"
CUTOFF, H = 36, 12

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    sim = simulate(squeeze_config())
    d = prepare(sim, CUTOFF)
    idata = fit(build_model(d), draws=1000, tune=1000, chains=4)
    _, report = check_diagnostics(idata)
    print("diagnostics", report, flush=True)
    idata.to_netcdf(OUT / "idata_squeeze36.nc")

    plan = funnel_plan(sim, CUTOFF, CUTOFF + H)
    fc = forecast(idata, d, plan, n_draws=1000)
    heur = heuristic_forecast(sim, CUTOFF, plan)
    gplan = growth_plan(sim, CUTOFF, H)
    truth = truth_waterfall(sim, CUTOFF, CUTOFF + H)
    paths_frame(fc, heur, gplan, truth).to_csv(OUT / "scenario_paths.csv", index=False)
    bridge = bridge_frame(fc, heur, truth)
    bridge.to_csv(OUT / "scenario_bridge.csv", index=False)
    print(bridge.query("segment == 'Total'").round(0), flush=True)

    seeds = seed_study(n_seeds=30, cutoff=CUTOFF, horizon=H)
    seeds.to_csv(OUT / "scenario_seeds.csv", index=False)
    print(seeds.groupby("segment")[["growth_plan_err", "heuristic_err", "structural_err", "structural_in_80"]]
          .agg(["mean", "std"]).round(3))
