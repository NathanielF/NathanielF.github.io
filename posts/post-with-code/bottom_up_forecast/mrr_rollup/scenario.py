"""The '2026 squeeze': a miss against plan, and where it comes from.

Two top-down plans are compared with the structural roll-up:

* ``growth_plan``: continue the trailing 12-month growth rate of End MRR
  (a log-linear fit per segment). This is the plan with no components at all.
* the trailing-average heuristic (``baseline.heuristic_forecast``): a
  spreadsheet plan with components, but flat rates and no lags.

The scenario's causes are visible at the cutoff: the launch-offer spike sits in
the funnel history, the cut sits in the funnel plan, and the in-flight sales
cohorts sit in the conversion data. The growth plan uses none of them. The
heuristic uses the funnel plan, but with no lags.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import funnel_plan, truth_waterfall
from .baseline import heuristic_forecast
from .data import prepare
from .rollup import COMPONENTS, Forecast, forecast, oracle_posterior
from .simulate import SEGMENTS, SimResult, simulate, squeeze_config

FLOWS = ["new", "expansion", "contraction", "churn"]


def growth_plan(sim: SimResult, cutoff: int, horizon: int, window: int = 12) -> np.ndarray:
    """(H, S) End MRR from extending each segment's trailing growth rate."""
    a = sim.mrr_actuals
    t_fit = np.arange(cutoff - window, cutoff)
    t_new = np.arange(cutoff, cutoff + horizon)
    out = np.zeros((horizon, len(SEGMENTS)))
    for s, seg in enumerate(SEGMENTS):
        y = a[(a.segment == seg)].set_index("month")["end"].loc[t_fit].to_numpy()
        b = np.polyfit(t_fit, np.log(y), 1)
        out[:, s] = np.exp(np.polyval(b, t_new))
    return out


def _with_total(x: np.ndarray) -> np.ndarray:
    """Append a Total along the last segment axis."""
    return np.concatenate([x, x.sum(axis=-1, keepdims=True)], axis=-1)


def paths_frame(fc: Forecast, heur: np.ndarray, gplan: np.ndarray, truth: np.ndarray) -> pd.DataFrame:
    """Monthly End MRR and flows: plans, posterior P10/P50/P90, realised."""
    rows = []
    segs = SEGMENTS + ["Total"]
    for comp in ["end"] + FLOWS:
        k = COMPONENTS.index(comp)
        post = _with_total(fc.waterfall[..., k])                     # (D, H, S+1)
        q10, q50, q90 = np.quantile(post, [0.1, 0.5, 0.9], axis=0)
        h = _with_total(heur[..., k])
        y = _with_total(truth[..., k])
        g = _with_total(gplan) if comp == "end" else np.full_like(h, np.nan)
        for i, t in enumerate(fc.months):
            for j, seg in enumerate(segs):
                rows.append({"month": t, "segment": seg, "component": comp, "growth_plan": g[i, j],
                             "heuristic": h[i, j], "p10": q10[i, j], "p50": q50[i, j], "p90": q90[i, j],
                             "actual": y[i, j]})
    return pd.DataFrame(rows)


def bridge_frame(fc: Forecast, heur: np.ndarray, truth: np.ndarray) -> pd.DataFrame:
    """12-month sums of each flow, plus End at the horizon: plan vs structural vs realised."""
    rows = []
    segs = SEGMENTS + ["Total"]
    for comp in FLOWS + ["end"]:
        k = COMPONENTS.index(comp)
        agg = (lambda x: x.sum(axis=-2)) if comp != "end" else (lambda x: x[..., -1, :])
        post = _with_total(agg(fc.waterfall[..., k]))                # (D, S+1)
        h = _with_total(agg(heur[..., k]))
        y = _with_total(agg(truth[..., k]))
        q10, q50, q90 = np.quantile(post, [0.1, 0.5, 0.9], axis=0)
        for j, seg in enumerate(segs):
            rows.append({"segment": seg, "component": comp, "heuristic_plan": h[j], "structural_p10": q10[j],
                         "structural_p50": q50[j], "structural_p90": q90[j], "actual": y[j]})
    return pd.DataFrame(rows)


def seed_study(n_seeds: int = 30, cutoff: int = 36, horizon: int = 12, n_draws: int = 300) -> pd.DataFrame:
    """Across simulated squeeze worlds: Dec-26 End MRR error of each method.

    The structural forecast here uses the true parameters (oracle), so this
    measures the value of the structure itself, separate from estimation.
    """
    rows = []
    for seed in range(n_seeds):
        sim = simulate(squeeze_config(seed=seed))
        d = prepare(sim, cutoff)
        plan = funnel_plan(sim, cutoff, cutoff + horizon)
        truth = _with_total(truth_waterfall(sim, cutoff, cutoff + horizon)[-1, :, -1])
        fc = forecast(oracle_posterior(sim, d, n_draws), d, plan, n_draws=n_draws, seed=10_000 + seed)
        end = _with_total(fc.waterfall[:, -1, :, -1])
        heur = _with_total(heuristic_forecast(sim, cutoff, plan)[-1, :, -1])
        gp = _with_total(growth_plan(sim, cutoff, horizon)[-1])
        lo, hi = np.quantile(end, [0.1, 0.9], axis=0)
        for j, seg in enumerate(SEGMENTS + ["Total"]):
            rows.append({"seed": seed, "segment": seg,
                         "growth_plan_err": gp[j] / truth[j] - 1,
                         "heuristic_err": heur[j] / truth[j] - 1,
                         "structural_err": np.median(end[:, j]) / truth[j] - 1,
                         "structural_in_80": float(lo[j] <= truth[j] <= hi[j])})
    return pd.DataFrame(rows)
