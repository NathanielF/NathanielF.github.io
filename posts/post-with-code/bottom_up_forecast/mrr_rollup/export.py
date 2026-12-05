"""Pigment-ready long tables from a posterior forecast.

Three tables:

* ``drivers_long``      - planning assumptions with mean / P10 / P50 / P90;
* ``mrr_waterfall_long`` - waterfall lines with mean / P10 / P50 / P90.
  Per-line quantiles are marginal: P50 lines do NOT sum to P50 End MRR.
  The means do sum exactly (expectation is linear);
* ``mrr_scenarios``     - whole waterfalls from the single posterior draws
  whose horizon-end total MRR sits nearest P10 / P50 / P90. Each scenario is
  one coherent path, so every line reconciles; load these as Pigment versions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .rollup import COMPONENTS, Forecast
from .simulate import BILLING, MAX_LAG, SEGMENTS, month_label

Q = {"P10": 0.1, "P50": 0.5, "P90": 0.9}


def _summ(x: np.ndarray) -> dict:
    out = {"mean": x.mean(axis=0)}
    for k, q in Q.items():
        out[k] = np.quantile(x, q, axis=0)
    return out


def _rows(arr, **labels):
    s = _summ(arr)
    return {**labels, **{k: float(v) for k, v in s.items()}}


def drivers_long(fc: Forecast) -> pd.DataFrame:
    par = fc.drivers["params"]
    periods = month_label(fc.months)
    rows = []
    for s, seg in enumerate(SEGMENTS):
        for h, per in enumerate(periods):
            rows.append(_rows(fc.drivers["conversion_rate"][:, h, s], segment=seg, billing_term="all",
                              driver="cohort_conversion_rate", period=per))
            rows.append(_rows(fc.drivers["avg_new_mrr"][:, h, s], segment=seg, billing_term="all",
                              driver="avg_new_mrr", period=per))
        cum_w = np.cumsum(par["w"][:, s, :], axis=1)
        for tau in range(MAX_LAG + 1):
            rows.append(_rows(cum_w[:, tau], segment=seg, billing_term="all",
                              driver=f"cum_share_converted_by_lag_{tau}", period="static"))
        rows.append(_rows(fc.drivers["ndr_12m"][:, s], segment=seg, billing_term="all",
                          driver="ndr_12m_new_cohort", period="static"))
        for b, bill in enumerate(BILLING):
            rows.append(_rows(par["theta"][:, s, b], segment=seg, billing_term=bill,
                              driver="billing_mix", period="static"))
        chi = 1 / (1 + np.exp(-par["chi"][:, s]))
        rows.append(_rows(chi, segment=seg, billing_term="monthly",
                          driver="monthly_logo_churn_month1", period="static"))
        for b, bill in [(1, "annual"), (2, "multi_year")]:
            ren = 1 - 1 / (1 + np.exp(-(par["psi"][:, s] + par["kappa_multi"] * (b == 2))))
            rows.append(_rows(ren, segment=seg, billing_term=bill,
                              driver="renewal_logo_retention", period="static"))
        rows.append(_rows(np.exp(par["eps"][:, s]), segment=seg, billing_term="all",
                          driver="monthly_expansion_rate_month1", period="static"))
        rows.append(_rows(np.exp(par["rho"][:, s]), segment=seg, billing_term="all",
                          driver="monthly_contraction_rate", period="static"))
    return pd.DataFrame(rows)


def waterfall_long(fc: Forecast) -> pd.DataFrame:
    periods = month_label(fc.months)
    rows = []
    segs = SEGMENTS + ["Total"]
    for si, seg in enumerate(segs):
        wf = fc.waterfall.sum(axis=2) if seg == "Total" else fc.waterfall[:, :, si]
        for h, per in enumerate(periods):
            for k, comp in enumerate(COMPONENTS):
                rows.append(_rows(wf[:, h, k], segment=seg, period=per, component=comp))
    return pd.DataFrame(rows)


def scenarios(fc: Forecast) -> pd.DataFrame:
    tot_end = fc.total("end")[:, -1]
    rows = []
    for name, q in Q.items():
        draw = int(np.argmin(np.abs(tot_end - np.quantile(tot_end, q))))
        wf = fc.waterfall[draw]
        for si, seg in enumerate(SEGMENTS):
            for h, per in enumerate(month_label(fc.months)):
                rows.append({"scenario": name, "draw": draw, "segment": seg, "period": per,
                             **{c: wf[h, si, k] for k, c in enumerate(COMPONENTS)}})
    return pd.DataFrame(rows)


def check_export(wf_long: pd.DataFrame, scen: pd.DataFrame, tol: float = 1e-6) -> dict:
    """Means reconcile line by line; scenarios reconcile line by line."""
    m = wf_long.pivot_table(index=["segment", "period"], columns="component", values="mean")
    mean_resid = (m["end"] - (m["begin"] + m["new"] + m["expansion"] - m["contraction"] - m["churn"])).abs().max()
    s_resid = (scen["end"] - (scen["begin"] + scen["new"] + scen["expansion"] - scen["contraction"] - scen["churn"])).abs().max()
    p = wf_long.pivot_table(index=["segment", "period"], columns="component", values="P50")
    p50_gap = (p["end"] - (p["begin"] + p["new"] + p["expansion"] - p["contraction"] - p["churn"])).abs().max()
    return {"mean_max_residual": float(mean_resid), "scenario_max_residual": float(s_resid),
            "p50_lines_gap_for_reference": float(p50_gap)}
