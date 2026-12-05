"""Precompute the intervention grid for the post's interactive explorer.

Two levers, applied to the '2026 squeeze' posterior at the December 2025 cutoff:

* funnel volume: 70%-130% of the 2026 funnel plan (marketing / pipeline spend);
* expansion rate: -30% to +30% on the monthly expansion rate of the book
  (eps -> eps + log(1 + x)), e.g. a seat-expansion or upsell programme.

Every scenario is a full roll-up with common random numbers, so each one is
paired with the baseline draw by draw. Writes outputs/intervention_grid.json.

    ~/mambaforge/envs/mrr_rollup/bin/python run_interventions.py
"""

import json
import time
from pathlib import Path

import numpy as np
import xarray as xr

from mrr_rollup.backtest import funnel_plan
from mrr_rollup.data import prepare
from mrr_rollup.rollup import COMPONENTS, apply_overrides, draw_params, simulate_forward
from mrr_rollup.simulate import month_label, simulate, squeeze_config

OUT = Path(__file__).parent / "outputs"
CUTOFF, H, N_DRAWS, SEED = 36, 12, 300, 2026
FUNNEL = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3]
EXPANSION = [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3]
FLOWS = ["new", "expansion", "contraction", "churn"]


def run(par, d, plan):
    return simulate_forward(par, d, plan, np.random.default_rng(SEED), crn=True).waterfall.sum(axis=2)  # (D, H, K)


if __name__ == "__main__":
    sim = simulate(squeeze_config())
    d = prepare(sim, CUTOFF)
    idata = xr.open_datatree(OUT / "idata_squeeze36.nc")
    par = draw_params(idata, N_DRAWS, seed=SEED)
    plan = funnel_plan(sim, CUTOFF, CUTOFF + H)
    hist = sim.mrr_actuals.groupby("month")["end"].sum()

    t0 = time.time()
    base = run(par, d, plan)
    k_end = COMPONENTS.index("end")
    scenarios = []
    for f in FUNNEL:
        for x in EXPANSION:
            wf = run(apply_overrides(par, {"eps": lambda e, x=x: e + np.log1p(x)}),
                     d, np.round(plan * f).astype(int))
            end = wf[..., k_end]
            delta_end = end[:, -1] - base[:, -1, k_end]
            sums = {c: wf[..., COMPONENTS.index(c)].sum(1) for c in FLOWS}
            base_sums = {c: base[..., COMPONENTS.index(c)].sum(1) for c in FLOWS}
            scenarios.append({
                "funnel": f, "expansion": x,
                "end_p10": np.quantile(end, 0.1, 0).round(0).tolist(),
                "end_p50": np.quantile(end, 0.5, 0).round(0).tolist(),
                "end_p90": np.quantile(end, 0.9, 0).round(0).tolist(),
                "flows_p50": {c: float(np.median(v).round(0)) for c, v in sums.items()},
                "flows_delta_p50": {c: float(np.median(sums[c] - base_sums[c]).round(0)) for c in FLOWS},
                "delta_end_dec": [float(q) for q in np.quantile(delta_end, [0.1, 0.5, 0.9]).round(0)],
                "begin": float(np.median(base[:, 0, 0]).round(0)),
            })
            print(f"funnel {f:.1f} expansion {x:+.1f}  dEnd P50 {np.median(delta_end)/1e3:,.0f}k"
                  f"  ({time.time() - t0:.0f}s)", flush=True)

    out = {
        "months": month_label(np.arange(CUTOFF, CUTOFF + H)),
        "history": [{"period": month_label(int(t)), "end": float(v)} for t, v in hist.loc[CUTOFF - 12:CUTOFF - 1].items()],
        "funnel_levels": FUNNEL, "expansion_levels": EXPANSION,
        "scenarios": scenarios,
    }
    (OUT / "intervention_grid.json").write_text(json.dumps(out))
    print("wrote", OUT / "intervention_grid.json")
