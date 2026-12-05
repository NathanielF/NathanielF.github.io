"""Turn tidy history tables into censored model arrays at a cutoff month.

Everything here uses only information available at the end of month
``cutoff - 1``: conversion cells with ``cohort + lag >= cutoff`` are
right-censored and dropped, retention rows after the cutoff are dropped,
and the book state (active logos and MRR per acquisition cell) is taken at
the close of ``cutoff - 1``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .simulate import BILLING, MAX_LAG, SEGMENTS, TERM_MONTHS, SimResult, fourier

SEG_IDX = {s: i for i, s in enumerate(SEGMENTS)}
BILL_IDX = {b: i for i, b in enumerate(BILLING)}


@dataclass
class ModelData:
    cutoff: int
    price_change_month: int
    coords: dict
    # conversion
    funnel: np.ndarray            # (cohort, segment)
    conv_c: np.ndarray            # observed-cell indices
    conv_s: np.ndarray
    conv_tau: np.ndarray
    conv_at_risk: np.ndarray
    conv_n: np.ndarray
    X_cohort: np.ndarray          # Fourier features of cohort month
    post_cohort: np.ndarray
    # monetization
    billing_counts: np.ndarray    # (segment, billing)
    mrr_s: np.ndarray             # sufficient-stat cells
    mrr_b: np.ndarray
    mrr_post: np.ndarray
    mrr_n: np.ndarray
    mrr_sum_log: np.ndarray
    mrr_sum_log2: np.ndarray
    # retention: churn rows
    ch_s: np.ndarray
    ch_b: np.ndarray
    ch_k: np.ndarray
    ch_at_risk: np.ndarray
    ch_n: np.ndarray
    # retention: expansion / contraction rows
    ex_s: np.ndarray
    ex_k: np.ndarray
    ex_A: np.ndarray
    ex_rate: np.ndarray
    co_s: np.ndarray
    co_renewal_contract: np.ndarray
    co_A: np.ndarray
    co_rate: np.ndarray
    # state at cutoff, for forecasting
    pending_at_risk: np.ndarray   # (cohort, segment): T minus conversions observed so far
    pending_next_lag: np.ndarray  # (cohort,) first unobserved lag
    book: pd.DataFrame            # acq_month, s, b, A, M at close of cutoff - 1
    end_mrr: np.ndarray           # (segment,) actual End MRR at cutoff - 1


def prepare(sim: SimResult, cutoff: int) -> ModelData:
    S, B, L = len(SEGMENTS), len(BILLING), MAX_LAG
    C = cutoff
    cohorts = np.arange(C)

    # ---- conversion -------------------------------------------------------
    f = sim.funnel[sim.funnel.month < C]
    funnel = f.pivot(index="month", columns="segment", values="volume")[SEGMENTS].to_numpy()

    conv = sim.conversions[sim.conversions.cohort < C].copy()
    conv["s"] = conv.segment.map(SEG_IDX)
    N = np.zeros((C, S, L + 1), dtype=int)
    N[conv.cohort, conv.s, conv.lag] = conv.n_converted
    cum_before = np.cumsum(N, axis=2) - N
    at_risk = funnel[:, :, None] - cum_before
    cc, ss, tt = np.meshgrid(cohorts, np.arange(S), np.arange(L + 1), indexing="ij")
    observed = (cc + tt) < C
    conv_c, conv_s, conv_tau = cc[observed], ss[observed], tt[observed]

    pending_next_lag = np.minimum(C - cohorts, L + 1)
    pending_at_risk = funnel - np.where(observed, N, 0).sum(axis=2)

    # ---- monetization -----------------------------------------------------
    nc = sim.new_customers[sim.new_customers.acq_month < C].copy()
    nc["s"] = nc.segment.map(SEG_IDX)
    nc["b"] = nc.billing.map(BILL_IDX)
    nc["post"] = (nc.acq_month >= sim.config.price_change_month).astype(int)
    nc["logm"] = np.log(nc.mrr)
    nc["logm2"] = nc.logm**2
    g = nc.groupby(["s", "b", "post"]).agg(n=("logm", "size"), s1=("logm", "sum"), s2=("logm2", "sum")).reset_index()
    billing_counts = np.zeros((S, B), dtype=int)
    bc = nc.groupby(["s", "b"]).size()
    for (s, b), n in bc.items():
        billing_counts[s, b] = n

    # ---- retention --------------------------------------------------------
    cm = sim.cohort_monthly[(sim.cohort_monthly.month < C)].copy()
    cm["s"] = cm.segment.map(SEG_IDX)
    cm["b"] = cm.billing.map(BILL_IDX)
    hist = cm[(cm.tenure >= 1) & (cm.A_begin > 0)]
    term = TERM_MONTHS[hist.b.to_numpy()]
    renewal = (hist.tenure.to_numpy() % term == 0)
    monthly = hist.b.to_numpy() == 0
    can_churn = monthly | renewal
    ch = hist[can_churn]

    A_surv = (hist.A_begin - hist.churned).to_numpy()
    M_surv = (hist.M_begin - hist.churn_mrr).to_numpy()
    live = (A_surv > 0) & (M_surv > 0)
    ex = hist[live]
    ex_rate = np.clip(ex.exp_mrr.to_numpy() / M_surv[live], 1e-10, None)
    co_mask = live & can_churn
    co = hist[co_mask]
    co_rate = np.clip(co.con_mrr.to_numpy() / M_surv[co_mask], 1e-10, None)

    last = cm[(cm.month == C - 1) & (cm.A_end > 0)]
    book = pd.DataFrame(
        {"acq_month": last.acq_month.to_numpy(), "s": last.s.to_numpy(), "b": last.b.to_numpy(),
         "A": last.A_end.to_numpy(), "M": last.M_end.to_numpy()}
    )
    act = sim.mrr_actuals[sim.mrr_actuals.month == C - 1].set_index("segment").loc[SEGMENTS]

    coords = {
        "segment": SEGMENTS,
        "billing": BILLING,
        "billing_contract": BILLING[1:],
        "cohort": cohorts,
        "cohort_step": cohorts[1:],
        "lag": np.arange(L + 1),
        "fourier": [f"{fn}_{k}" for k in range(1, 3) for fn in ("sin", "cos")],
    }
    return ModelData(
        cutoff=C,
        price_change_month=sim.config.price_change_month,
        coords=coords,
        funnel=funnel,
        conv_c=conv_c, conv_s=conv_s, conv_tau=conv_tau,
        conv_at_risk=at_risk[observed], conv_n=N[observed],
        X_cohort=fourier(cohorts),
        post_cohort=(cohorts >= sim.config.price_change_month).astype(float),
        billing_counts=billing_counts,
        mrr_s=g.s.to_numpy(), mrr_b=g.b.to_numpy(), mrr_post=g.post.to_numpy().astype(float),
        mrr_n=g.n.to_numpy().astype(float), mrr_sum_log=g.s1.to_numpy(), mrr_sum_log2=g.s2.to_numpy(),
        ch_s=ch.s.to_numpy(), ch_b=ch.b.to_numpy(), ch_k=ch.tenure.to_numpy().astype(float),
        ch_at_risk=ch.A_begin.to_numpy(), ch_n=ch.churned.to_numpy(),
        ex_s=ex.s.to_numpy(), ex_k=ex.tenure.to_numpy().astype(float), ex_A=A_surv[live].astype(float),
        ex_rate=ex_rate,
        co_s=co.s.to_numpy(), co_renewal_contract=(co.b.to_numpy() > 0).astype(float),
        co_A=A_surv[co_mask].astype(float), co_rate=co_rate,
        pending_at_risk=pending_at_risk, pending_next_lag=pending_next_lag,
        book=book, end_mrr=act["end"].to_numpy(),
    )
