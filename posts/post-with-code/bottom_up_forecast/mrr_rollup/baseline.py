"""The spreadsheet heuristic the Bayesian model is meant to replace.

* conversion  = trailing-6-month new logos / trailing-6-month funnel volume,
  applied to the plan funnel with no lag;
* new MRR     = trailing-6-month average MRR per new logo;
* churn, expansion, contraction = trailing-12-month dollar rates
  (component / Begin MRR), applied flat to the book.

It is a point forecast, rolled up with the same accounting identity.
"""

from __future__ import annotations

import numpy as np

from .rollup import COMPONENTS
from .simulate import SEGMENTS, SimResult


def heuristic_forecast(sim: SimResult, cutoff: int, funnel_plan: np.ndarray,
                       conv_window: int = 6, ret_window: int = 12) -> np.ndarray:
    """Return a (month, segment, component) waterfall for len(funnel_plan) months."""
    act = sim.mrr_actuals
    fun = sim.funnel
    H, S = funnel_plan.shape
    out = np.zeros((H, S, len(COMPONENTS)))
    for s, seg in enumerate(SEGMENTS):
        a = act[(act.segment == seg) & (act.month < cutoff)].sort_values("month")
        f = fun[(fun.segment == seg) & (fun.month < cutoff)].sort_values("month")
        ac, fc = a.tail(conv_window), f.tail(conv_window)
        conv = ac.new_logos.sum() / fc.volume.sum()
        arpa_new = ac.new.sum() / max(ac.new_logos.sum(), 1)
        ar = a.tail(ret_window)
        churn_r = ar.churn.sum() / ar.begin.sum()
        exp_r = ar.expansion.sum() / ar.begin.sum()
        con_r = ar.contraction.sum() / ar.begin.sum()
        end = a["end"].iloc[-1]
        for h in range(H):
            begin = end
            new = conv * funnel_plan[h, s] * arpa_new
            churn, exp_, con = churn_r * begin, exp_r * begin, con_r * begin
            end = begin + new + exp_ - con - churn
            out[h, s] = [begin, new, exp_, con, churn, end]
    return out
