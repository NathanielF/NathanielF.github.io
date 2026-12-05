"""Interventions and root-cause attribution on top of the structural roll-up.

* `intervention_effect`: forecast with and without an intervention, from the
  same posterior draws and the same random seed, and return the per-draw
  difference in the MRR waterfall.
* `variance_bridge`: attribute the gap between a plan and an outcome to
  driver groups (funnel, conversion, monetization, retention) by swapping each
  group from its plan values to its realised values. Swap order matters when
  drivers interact, so contributions are Shapley values: the average marginal
  effect over every order. They are computed per posterior draw, which gives
  each contribution an uncertainty band.

Common random numbers: every scenario runs the forward simulation with
``crn=True`` and the same seed. Each random draw is then an inverse-CDF
transform of the same uniform, so differences between scenarios reflect the
drivers, not fresh noise.
"""

from __future__ import annotations

import itertools
from math import factorial

import numpy as np
import pandas as pd

from .data import ModelData
from .rollup import COMPONENTS, Forecast, apply_overrides, draw_params, simulate_forward
from .simulate import SEGMENTS

GROUPS: dict[str, list[str] | None] = {
    "funnel volume": None,  # swaps the funnel plan rather than parameters
    "conversion": ["p", "gamma", "sigma_gamma", "a", "beta", "delta", "w"],
    "monetization": ["theta", "nu", "zeta", "pi", "sigma_mrr"],
    "retention": ["chi", "lam", "psi", "kappa_multi", "eps", "phi", "conc_exp", "rho", "eta", "conc_con"],
}


def _end_by_segment(fc: Forecast) -> np.ndarray:
    """(draw, segment + Total) End MRR at the final forecast month."""
    end = fc.waterfall[:, -1, :, COMPONENTS.index("end")]
    return np.concatenate([end, end.sum(-1, keepdims=True)], axis=-1)


def intervention_effect(idata, d: ModelData, funnel_plan: np.ndarray, overrides: dict | None = None,
                        funnel_override: np.ndarray | None = None, n_draws: int = 1000, seed: int = 7):
    """Return (baseline, intervened, delta) where delta = intervened - baseline waterfalls."""
    par = draw_params(idata, n_draws, seed)
    base = simulate_forward(par, d, funnel_plan, np.random.default_rng(seed + 1), crn=True)
    alt_plan = funnel_plan if funnel_override is None else funnel_override
    alt = simulate_forward(apply_overrides(par, overrides), d, alt_plan, np.random.default_rng(seed + 1), crn=True)
    return base, alt, alt.waterfall - base.waterfall


def variance_bridge(par_plan: dict, par_real: dict, d: ModelData, funnel_plan: np.ndarray,
                    funnel_real: np.ndarray, actual_end: np.ndarray | None = None, seed: int = 11,
                    groups: dict = GROUPS) -> tuple[pd.DataFrame, dict]:
    """Shapley attribution of End MRR at the horizon: plan drivers -> realised drivers.

    Parameters
    ----------
    par_plan, par_real
        Per-draw parameter dicts with the same number of draws, e.g. the posterior
        at the planning date and a refit (or, in simulation, the truth).
    funnel_plan, funnel_real
        (H, S) funnel volumes assumed in the plan and realised.
    actual_end
        Optional (S,) realised End MRR at the horizon. If given, the residual
        between it and the forecast under realised drivers is reported as noise.

    Returns
    -------
    A summary DataFrame (segment, step, mean, p10, p90) and the per-draw
    Shapley arrays.
    """
    names = list(groups)
    n = len(names)
    value = {}
    for mask in itertools.product([0, 1], repeat=n):
        par, funnel = dict(par_plan), funnel_plan
        for g, on in zip(names, mask):
            if not on:
                continue
            if groups[g] is None:
                funnel = funnel_real
            else:
                for k in groups[g]:
                    par[k] = par_real[k]
        fc = simulate_forward(par, d, funnel, np.random.default_rng(seed), crn=True)
        value[mask] = _end_by_segment(fc)                     # (draw, S+1)

    shap = {}
    for i, g in enumerate(names):
        phi = 0.0
        for mask in value:
            if mask[i]:
                continue
            k = sum(mask)
            w = factorial(k) * factorial(n - k - 1) / factorial(n)
            with_g = tuple(1 if j == i else m for j, m in enumerate(mask))
            phi = phi + w * (value[with_g] - value[mask])
        shap[g] = phi

    plan_v = value[(0,) * n]
    real_v = value[(1,) * n]
    rows = []
    segs = SEGMENTS + ["Total"]

    def add(step, arr):
        for j, seg in enumerate(segs):
            x = arr[:, j] if np.ndim(arr) == 2 else np.full(plan_v.shape[0], arr[j])
            rows.append({"segment": seg, "step": step, "mean": x.mean(),
                         "p10": np.quantile(x, 0.1), "p90": np.quantile(x, 0.9)})

    add("plan", plan_v)
    for g in names:
        add(g, shap[g])
    add("expected under realised drivers", real_v)
    if actual_end is not None:
        actual = np.append(actual_end, actual_end.sum())
        add("noise", actual[None, :] - real_v)
        add("actual", actual)
    # Shapley efficiency: contributions sum exactly to the change, draw by draw.
    assert np.allclose(sum(shap.values()), real_v - plan_v)
    return pd.DataFrame(rows), {"shapley": shap, "plan": plan_v, "realised_drivers": real_v}
