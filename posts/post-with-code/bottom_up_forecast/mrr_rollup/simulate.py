"""Synthetic data generator for an e-signature SaaS funnel and MRR book.

The generator follows the same structure as the model in `model.py`:

* top-of-funnel volumes T[c, s] with growth and seasonality,
* cohort conversion p[c, s] on the logit scale (anchor + Fourier seasonality +
  Gaussian random-walk drift + a pricing/packaging shift),
* a lag distribution w[s, tau] that spreads conversions over months 0..L,
* a billing-term mix and a log-normal starting MRR per new customer,
* logo churn (monthly every month, contracted terms only at renewal),
  expansion and contraction among survivors.

A burn-in of ``burn_in`` months runs before month 0 so the observed window
starts with a realistic legacy book. Only months ``0..n_months-1`` are
returned.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit, logit

SEGMENTS = ["PLG", "SMB", "MM", "ENT"]
BILLING = ["monthly", "annual", "multi_year"]
TERM_MONTHS = np.array([1, 12, 24])
MAX_LAG = 12
N_FOURIER = 2
START = pd.Period("2023-01", freq="M")


def month_label(t: int | np.ndarray) -> list[str] | str:
    """Calendar label for integer month index (0 = Jan 2023)."""
    if np.ndim(t) == 0:
        return str(START + int(t))
    return [str(START + int(x)) for x in np.asarray(t)]


def fourier(t: np.ndarray, n_order: int = N_FOURIER, period: int = 12) -> np.ndarray:
    """Fourier features of calendar month index, shape (len(t), 2 * n_order)."""
    t = np.asarray(t, dtype=float)
    cols = []
    for k in range(1, n_order + 1):
        cols.append(np.sin(2 * np.pi * k * t / period))
        cols.append(np.cos(2 * np.pi * k * t / period))
    return np.stack(cols, axis=-1)


def gamma_lag_weights(mean_lag: float, sd_lag: float, max_lag: int = MAX_LAG) -> np.ndarray:
    """Discretised, truncated Gamma lag distribution on 0..max_lag."""
    shape = (mean_lag / sd_lag) ** 2
    scale = sd_lag**2 / mean_lag
    edges = np.arange(max_lag + 2, dtype=float)
    cdf = stats.gamma.cdf(edges, a=shape, scale=scale)
    w = np.diff(cdf)
    return w / w.sum()


# Domain anchors shared by the simulator truth and the model priors.
CONVERSION_ANCHOR = np.array([0.07, 0.13, 0.19, 0.24])
LAG_MEAN = np.array([0.7, 1.5, 3.0, 6.0])
LAG_SD = np.array([0.8, 1.2, 1.8, 2.5])
NEW_MRR_ANCHOR = np.array([40.0, 300.0, 2500.0, 15000.0])
MONTHLY_CHURN_ANCHOR = np.array([0.06, 0.04, 0.025, 0.02])
RENEWAL_CHURN_ANCHOR = np.array([0.25, 0.18, 0.12, 0.08])
EXPANSION_ANCHOR = np.array([0.012, 0.015, 0.02, 0.025])
CONTRACTION_ANCHOR = np.array([0.006, 0.006, 0.008, 0.01])


@dataclass
class SimConfig:
    n_months: int = 48
    burn_in: int = 24
    seed: int = 42
    price_change_month: int = 24
    # funnel
    base_volume: np.ndarray = field(default_factory=lambda: np.array([15000.0, 800.0, 150.0, 40.0]))
    monthly_growth: np.ndarray = field(default_factory=lambda: np.array([0.015, 0.01, 0.01, 0.008]))
    funnel_noise: float = 0.05
    # conversion
    # True values deliberately differ from the model's prior anchors.
    conv_base: np.ndarray = field(default_factory=lambda: np.array([0.06, 0.145, 0.17, 0.27]))
    lag_mean: np.ndarray = field(default_factory=lambda: np.array([0.6, 1.8, 2.6, 6.8]))
    lag_sd: np.ndarray = field(default_factory=lambda: np.array([0.7, 1.4, 1.6, 2.8]))
    beta_fourier: np.ndarray = field(default_factory=lambda: np.array([0.10, -0.05, 0.03, 0.02]))
    sigma_gamma: float = 0.03
    delta_price: np.ndarray = field(default_factory=lambda: np.array([-0.15, -0.12, -0.03, 0.0]))
    # monetization
    billing_mix: np.ndarray = field(
        default_factory=lambda: np.array(
            [[0.72, 0.26, 0.02], [0.35, 0.60, 0.05], [0.05, 0.75, 0.20], [0.01, 0.55, 0.44]]
        )
    )
    log_mrr_seg: np.ndarray = field(default_factory=lambda: np.log([45.0, 280.0, 2700.0, 14000.0]))
    zeta_billing: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.10, 0.25]))
    pi_price: np.ndarray = field(default_factory=lambda: np.array([0.18, 0.15, 0.05, 0.0]))
    sigma_mrr: np.ndarray = field(default_factory=lambda: np.array([0.5, 0.6, 0.6, 0.7]))
    # retention
    chi: np.ndarray = field(default_factory=lambda: logit([0.055, 0.042, 0.022, 0.018]))
    lam: np.ndarray = field(default_factory=lambda: np.array([-0.25, -0.25, -0.2, -0.2]))
    psi: np.ndarray = field(default_factory=lambda: logit([0.22, 0.20, 0.11, 0.09]))
    kappa_multi: float = -0.3
    eps: np.ndarray = field(default_factory=lambda: np.log([0.011, 0.016, 0.019, 0.027]))
    phi: np.ndarray = field(default_factory=lambda: np.array([-0.15, -0.15, -0.1, -0.1]))
    conc_exp: float = 0.5
    rho: np.ndarray = field(default_factory=lambda: np.log([0.0065, 0.0055, 0.0085, 0.011]))
    eta_renewal: float = np.log(6.0)
    conc_con: float = 0.5
    # ---- stress scenario (off by default; no extra random draws) ----------
    # Annual-prepay launch offer alongside the price change: a funnel boost for
    # the sales-led segments and an annual-heavy billing mix for deals landing
    # in the offer window. The resulting contracts renew a year later.
    push_cohorts: tuple = ()               # funnel cohort months boosted
    push_funnel_boost: np.ndarray = field(default_factory=lambda: np.array([1.0, 1.4, 1.4, 1.4]))
    push_acq_months: tuple = ()            # acquisition months with the promo mix
    push_billing_mix: np.ndarray = field(default_factory=lambda: np.array([0.05, 0.90, 0.05]))
    push_segments: tuple = (1, 2, 3)
    # Marketing cut in the forward plan: funnel volume multiplier from a month on.
    funnel_cut_month: int | None = None
    funnel_cut: np.ndarray = field(default_factory=lambda: np.array([0.75, 0.85, 0.85, 1.0]))


def squeeze_config(**kw) -> "SimConfig":
    """The '2026 squeeze': annual-prepay push in 2025, marketing cut in 2026."""
    return SimConfig(
        push_cohorts=(24, 25, 26),
        push_acq_months=tuple(range(24, 30)),
        funnel_cut_month=36,
        funnel_cut=np.array([0.70, 0.80, 0.80, 0.80]),
        push_funnel_boost=np.array([1.0, 1.6, 1.6, 1.6]),
        **kw,
    )


@dataclass
class SimResult:
    config: SimConfig
    funnel: pd.DataFrame
    conversions: pd.DataFrame
    new_customers: pd.DataFrame
    cohort_monthly: pd.DataFrame
    mrr_actuals: pd.DataFrame
    truth: dict


def is_renewal(tenure: np.ndarray, billing_idx: np.ndarray) -> np.ndarray:
    """True where a tenure month is a renewal month for the billing term."""
    term = TERM_MONTHS[billing_idx]
    return (tenure > 0) & (tenure % term == 0)


def simulate(config: SimConfig | None = None) -> SimResult:
    cfg = config or SimConfig()
    rng = np.random.default_rng(cfg.seed)
    S, B, L = len(SEGMENTS), len(BILLING), MAX_LAG
    U = cfg.burn_in + cfg.n_months  # internal months; t = u - burn_in
    t_all = np.arange(U) - cfg.burn_in

    # ---- top of funnel -------------------------------------------------
    moy = np.mod(t_all, 12)
    season = np.zeros((U, S))
    season[:, 0] = 0.15 * (moy == 0) - 0.15 * (moy == 7) + 0.05 * np.cos(2 * np.pi * moy / 12)
    season[:, 1:] = 0.08 * np.isin(moy, [2, 5, 8, 11])[:, None] + 0.10 * (moy == 11)[:, None]
    trend = np.exp(np.outer(t_all, np.log1p(cfg.monthly_growth)))
    lam_funnel = cfg.base_volume * trend * np.exp(season + rng.normal(0, cfg.funnel_noise, (U, S)))
    for c in cfg.push_cohorts:
        lam_funnel[c + cfg.burn_in] *= cfg.push_funnel_boost
    if cfg.funnel_cut_month is not None:
        lam_funnel[t_all >= cfg.funnel_cut_month] *= cfg.funnel_cut
    T = rng.poisson(lam_funnel)

    # ---- conversion ----------------------------------------------------
    X = fourier(t_all)
    gamma = np.concatenate([[0.0], np.cumsum(rng.normal(0, cfg.sigma_gamma, U - 1))])
    gamma -= gamma[cfg.burn_in]  # anchor the drift at month 0
    post_cohort = (t_all >= cfg.price_change_month).astype(float)
    logit_p = (
        logit(cfg.conv_base)[None, :]
        + (X @ cfg.beta_fourier)[:, None]
        + gamma[:, None]
        + cfg.delta_price[None, :] * post_cohort[:, None]
    )
    p = expit(logit_p)
    w = np.stack([gamma_lag_weights(m, s) for m, s in zip(cfg.lag_mean, cfg.lag_sd)])  # (S, L+1)
    N = np.zeros((U, S, L + 1), dtype=int)
    for s in range(S):
        probs = np.concatenate([p[:, s : s + 1] * w[s][None, :], 1 - p[:, s : s + 1]], axis=1)
        N[:, s, :] = rng.multinomial(T[:, s], probs)[:, : L + 1]

    # new customers landing in each internal month
    n_new = np.zeros((U, S), dtype=int)
    new_rows = []
    for c in range(U):
        for tau in range(L + 1):
            a = c + tau
            if a >= U:
                break
            n_new[a] += N[c, :, tau]
    n_new_b = np.zeros((U, S, B), dtype=int)
    mrr_new_b = np.zeros((U, S, B))
    post_acq = (t_all >= cfg.price_change_month).astype(float)
    for a in range(U):
        for s in range(S):
            if n_new[a, s] == 0:
                continue
            promo = t_all[a] in cfg.push_acq_months and s in cfg.push_segments
            counts = rng.multinomial(n_new[a, s], cfg.push_billing_mix if promo else cfg.billing_mix[s])
            n_new_b[a, s] = counts
            for b in range(B):
                if counts[b] == 0:
                    continue
                mu = cfg.log_mrr_seg[s] + cfg.zeta_billing[b] + cfg.pi_price[s] * post_acq[a]
                m = np.exp(rng.normal(mu, cfg.sigma_mrr[s], counts[b]))
                mrr_new_b[a, s, b] = m.sum()
                if t_all[a] >= 0:
                    new_rows.append(
                        pd.DataFrame(
                            {"acq_month": t_all[a], "segment": SEGMENTS[s], "billing": BILLING[b], "mrr": m}
                        )
                    )

    # ---- retention roll-forward -----------------------------------------
    A = np.zeros((U, S, B), dtype=int)  # active logos by acquisition cell
    M = np.zeros((U, S, B))
    seg_idx = np.broadcast_to(np.arange(S)[None, :, None], (U, S, B))
    bill_idx = np.broadcast_to(np.arange(B)[None, None, :], (U, S, B))
    rows, actual_rows = [], []
    for u in range(U):
        existing = (np.arange(U)[:, None, None] < u) & (A > 0)
        k = np.broadcast_to((u - np.arange(U))[:, None, None], (U, S, B)).astype(float)
        renew = is_renewal(k.astype(int), bill_idx)
        monthly = bill_idx == 0
        k_safe = np.maximum(k, 1.0)
        h = np.where(
            monthly,
            expit(cfg.chi[seg_idx] + cfg.lam[seg_idx] * np.log(k_safe)),
            np.where(renew, expit(cfg.psi[seg_idx] + cfg.kappa_multi * (bill_idx == 2)), 0.0),
        )
        h = np.where(existing, h, 0.0)
        A_begin, M_begin = A.copy(), M.copy()
        D = rng.binomial(A, h)
        churn_mrr = np.where(A > 0, M * D / np.maximum(A, 1), 0.0)
        A_surv = A - D
        M_surv = M - churn_mrr
        e = np.exp(cfg.eps[seg_idx] + cfg.phi[seg_idx] * np.log(k_safe))
        shape_e = cfg.conc_exp * np.maximum(A_surv, 1)
        exp_rate = rng.gamma(shape_e, e / shape_e)
        can_con = monthly | renew
        q = np.exp(cfg.rho[seg_idx] + cfg.eta_renewal * (renew & ~monthly))
        shape_q = cfg.conc_con * np.maximum(A_surv, 1)
        con_rate = np.minimum(rng.gamma(shape_q, q / shape_q), 0.95)
        live = existing & (A_surv > 0)
        exp_mrr = np.where(live, M_surv * exp_rate, 0.0)
        con_mrr = np.where(live & can_con, M_surv * con_rate, 0.0)
        A = np.where(existing, A_surv, A)
        M = np.where(existing, M_surv + exp_mrr - con_mrr, M)
        # new cells acquired this month (tenure 0)
        A[u] = n_new_b[u]
        M[u] = mrr_new_b[u]

        t = t_all[u]
        if t < 0:
            continue
        idx = np.argwhere(existing | (np.arange(U)[:, None, None] == u) & (A > 0))
        for a, s, b in idx:
            is_new = a == u
            rows.append(
                (
                    t_all[a], s, b, t, u - a,
                    A_begin[a, s, b] if not is_new else n_new_b[u, s, b],
                    0 if is_new else D[a, s, b],
                    A[a, s, b],
                    M_begin[a, s, b] if not is_new else mrr_new_b[u, s, b],
                    0.0 if is_new else churn_mrr[a, s, b],
                    0.0 if is_new else exp_mrr[a, s, b],
                    0.0 if is_new else con_mrr[a, s, b],
                    M[a, s, b],
                )
            )
        for s in range(S):
            ex = existing[:, s, :]
            actual_rows.append(
                (
                    t, s,
                    M_begin[:, s, :][ex].sum(),
                    mrr_new_b[u, s].sum(),
                    exp_mrr[:, s, :].sum(),
                    con_mrr[:, s, :].sum(),
                    churn_mrr[:, s, :][ex].sum(),
                    M[:, s, :].sum(),
                    n_new[u, s],
                    A[:, s, :].sum(),
                )
            )

    cm = pd.DataFrame(
        rows,
        columns=[
            "acq_month", "seg", "bill", "month", "tenure", "A_begin", "churned", "A_end",
            "M_begin", "churn_mrr", "exp_mrr", "con_mrr", "M_end",
        ],
    )
    cm["segment"] = np.array(SEGMENTS)[cm.seg]
    cm["billing"] = np.array(BILLING)[cm.bill]
    cm = cm.drop(columns=["seg", "bill"])

    act = pd.DataFrame(
        actual_rows,
        columns=["month", "seg", "begin", "new", "expansion", "contraction", "churn", "end", "new_logos", "active_logos"],
    )
    act.insert(1, "segment", np.array(SEGMENTS)[act.seg])
    act = act.drop(columns="seg")
    act.insert(1, "period", month_label(act.month.to_numpy()))

    obs = slice(cfg.burn_in, U)
    funnel = pd.DataFrame(
        {
            "month": np.repeat(t_all[obs], S),
            "segment": np.tile(SEGMENTS, cfg.n_months),
            "volume": T[obs].reshape(-1),
        }
    )
    cc, ss, tt = np.meshgrid(np.arange(cfg.burn_in, U), np.arange(S), np.arange(L + 1), indexing="ij")
    conv = pd.DataFrame(
        {
            "cohort": t_all[cc.ravel()],
            "segment": np.array(SEGMENTS)[ss.ravel()],
            "lag": tt.ravel(),
            "n_converted": N[cc.ravel(), ss.ravel(), tt.ravel()],
        }
    )
    conv["landing_month"] = conv.cohort + conv.lag
    conv = conv[conv.landing_month < cfg.n_months].reset_index(drop=True)

    truth = {
        "a": logit(cfg.conv_base),
        "p": p[obs],
        "gamma": gamma[obs],
        "w": w,
        "beta": cfg.beta_fourier,
        "sigma_gamma": cfg.sigma_gamma,
        "delta": cfg.delta_price,
        "theta": cfg.billing_mix,
        "nu": cfg.log_mrr_seg,
        "zeta": cfg.zeta_billing,
        "pi": cfg.pi_price,
        "sigma_mrr": cfg.sigma_mrr,
        "chi": cfg.chi,
        "lam": cfg.lam,
        "psi": cfg.psi,
        "kappa_multi": cfg.kappa_multi,
        "eps": cfg.eps,
        "phi": cfg.phi,
        "rho": cfg.rho,
        "eta": cfg.eta_renewal,
    }
    return SimResult(
        config=cfg,
        funnel=funnel,
        conversions=conv,
        new_customers=pd.concat(new_rows, ignore_index=True),
        cohort_monthly=cm,
        mrr_actuals=act,
        truth=truth,
    )
