"""Posterior-predictive MRR roll-up.

For every posterior draw we roll the book forward month by month:

1. in-flight and future funnel cohorts convert by sequential binomials on the
   lag hazard (right-censored cohorts resume from their first unseen lag),
2. new logos are split across billing terms and priced (sum of log-normals,
   moment-matched to a Gamma),
3. existing acquisition cells churn (monthly, or at renewal), then survivors
   expand and contract,
4. the waterfall is assembled and End MRR is *constructed* from

       End_t = Begin_t + New_t + Expansion_t - Contraction_t - Churn_t,

   with Begin_t = End_{t-1}, so it reconciles inside every draw.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats
from scipy.special import expit

from .data import ModelData
from .simulate import BILLING, MAX_LAG, SEGMENTS, TERM_MONTHS, fourier, month_label

COMPONENTS = ["begin", "new", "expansion", "contraction", "churn", "end"]


@dataclass
class Forecast:
    months: np.ndarray            # calendar month indices
    waterfall: np.ndarray         # (draw, month, segment, component)
    new_logos: np.ndarray         # (draw, month, segment)
    drivers: dict                 # name -> array with leading draw axis

    def total(self, component: str = "end") -> np.ndarray:
        return self.waterfall[..., COMPONENTS.index(component)].sum(axis=2)

    def segment(self, component: str = "end") -> np.ndarray:
        return self.waterfall[..., COMPONENTS.index(component)]


def _posterior_draws(idata, n_draws: int, rng: np.random.Generator) -> dict:
    post = idata["posterior"]
    post = post.to_dataset() if hasattr(post, "to_dataset") else post
    post = post.stack(sample=("chain", "draw"))
    n_total = post.sizes["sample"]
    idx = rng.choice(n_total, size=min(n_draws, n_total), replace=False)
    names = [
        "p", "gamma", "sigma_gamma", "a", "beta", "delta", "w", "theta", "nu", "zeta", "pi",
        "sigma_mrr", "chi", "lam", "psi", "kappa_multi", "eps", "phi", "conc_exp", "rho", "eta", "conc_con",
    ]
    out = {}
    for n in names:
        arr = post[n].transpose("sample", ...).to_numpy()
        out[n] = arr[idx]
    return out


def churn_hazard(par, s, b, k):
    """Monthly logo-churn probability per (draw, cell); zero off renewal for contracts."""
    k = np.maximum(k, 1)
    monthly = b == 0
    renew = (k % TERM_MONTHS[b]) == 0
    h_m = expit(par["chi"][:, s] + par["lam"][:, s] * np.log(k))
    h_r = expit(par["psi"][:, s] + par["kappa_multi"][:, None] * (b == 2))
    return np.where(monthly, h_m, np.where(renew, h_r, 0.0)), monthly, renew


def ndr_12(par) -> np.ndarray:
    """Expected 12-month net dollar retention of a new cohort, per (draw, segment).

    Billing terms are mixed by their share of new MRR (theta x mean MRR).
    """
    S, B = len(SEGMENTS), len(BILLING)
    D = par["chi"].shape[0]
    out = np.zeros((D, S, B))
    for s in range(S):
        for b in range(B):
            ret = np.ones(D)
            for k in range(1, 13):
                h, monthly, renew = churn_hazard(par, np.array([s]), np.array([b]), np.array([k]))
                e = np.exp(par["eps"][:, s] + par["phi"][:, s] * np.log(k))
                q = np.exp(par["rho"][:, s] + par["eta"] * (renew & ~monthly)[0])
                q = q * (monthly | renew)[0]
                ret = ret * (1 - h[:, 0]) * (1 + e - q)
            out[:, s, b] = ret
    mean_mrr = np.exp(par["nu"][:, :, None] + par["zeta"][:, None, :] + 0.5 * par["sigma_mrr"][:, :, None] ** 2)
    wgt = par["theta"] * mean_mrr
    return (out * wgt).sum(-1) / wgt.sum(-1)


def apply_overrides(par: dict, overrides: dict | None) -> dict:
    """Intervene on parameters before the roll-up.

    Each override is either a value, broadcast to the parameter's per-draw
    shape, or a function of the current per-draw array. For example,
    ``{"psi": lambda x: x - 0.3}`` lowers renewal-churn log-odds by 0.3 in every
    segment. Interventions act on the forecast only. Historical cohort
    probabilities ``p`` are data-informed draws, so changing ``a`` or ``delta``
    moves future cohorts, not in-flight ones.
    """
    if not overrides:
        return par
    out = dict(par)
    for name, v in overrides.items():
        if name not in out:
            raise KeyError(f"Unknown parameter {name!r}; choose from {sorted(out)}")
        new = v(out[name]) if callable(v) else np.broadcast_to(v, out[name].shape)
        out[name] = np.array(new, dtype=float)
    return out


def draw_params(idata, n_draws: int = 1000, seed: int = 7) -> dict:
    """Sample ``n_draws`` posterior draws as a dict of arrays (draw axis first)."""
    return _posterior_draws(idata, n_draws, np.random.default_rng(seed))


def forecast(
    idata,
    d: ModelData,
    funnel_plan: np.ndarray,
    n_draws: int = 1000,
    seed: int = 7,
    overrides: dict | None = None,
) -> Forecast:
    """Simulate H = len(funnel_plan) months beyond the cutoff for each posterior draw.

    ``overrides`` applies an intervention to the parameters (see `apply_overrides`).
    Interventions on volume go through ``funnel_plan``.
    """
    rng = np.random.default_rng(seed)
    par = apply_overrides(_posterior_draws(idata, n_draws, rng), overrides)
    return simulate_forward(par, d, funnel_plan, rng)


class _Sampler:
    """Random draws for the roll-up.

    With ``crn=False`` this uses NumPy's fast samplers. With ``crn=True`` every
    draw is an inverse-CDF transform of a uniform taken in a fixed order, so two
    runs with the same seed share their random numbers exactly (common random
    numbers). A changed churn rate then changes only the draws it touches, which
    makes intervention effects and attributions paired and low-noise. It is
    about 10x slower.
    """

    def __init__(self, rng: np.random.Generator, crn: bool):
        self.rng, self.crn = rng, crn

    def _u(self, shape):
        return np.clip(self.rng.random(shape), 1e-12, 1 - 1e-12)

    def binomial(self, n, p):
        n, p = np.broadcast_arrays(np.asarray(n), np.asarray(p, dtype=float))
        if not self.crn:
            return self.rng.binomial(n, p)
        k = stats.binom.ppf(self._u(n.shape), n, p)
        return np.where((n > 0) & (p > 0), np.nan_to_num(k), 0).astype(np.int64)

    def gamma(self, shape, scale):
        shape, scale = np.broadcast_arrays(np.asarray(shape, dtype=float), np.asarray(scale, dtype=float))
        if not self.crn:
            return self.rng.gamma(shape, scale)
        return stats.gamma.ppf(self._u(shape.shape), shape) * scale

    def multinomial(self, n, pvals):
        if not self.crn:
            return self.rng.multinomial(n, pvals)
        out = np.zeros(pvals.shape, dtype=np.int64)
        remaining, rest = n.astype(np.int64), np.ones(n.shape)
        for b in range(pvals.shape[-1] - 1):  # sequential conditional binomials
            pb = np.clip(pvals[..., b] / np.maximum(rest, 1e-12), 0.0, 1.0)
            out[..., b] = self.binomial(remaining, pb)
            remaining = remaining - out[..., b]
            rest = rest - pvals[..., b]
        out[..., -1] = remaining
        return out


def simulate_forward(par: dict, d: ModelData, funnel_plan: np.ndarray, rng: np.random.Generator,
                     crn: bool = False) -> Forecast:
    """Roll the book forward for every parameter draw in ``par``.

    ``crn=True`` uses common random numbers (see `_Sampler`); use it when
    comparing scenarios draw by draw.
    """
    rs = _Sampler(rng, crn)
    H, S = funnel_plan.shape
    B, L, C = len(BILLING), MAX_LAG, d.cutoff
    Dn = par["chi"].shape[0]
    months = np.arange(C, C + H)

    # ---- conversion probabilities for in-flight and future cohorts -------
    steps = rng.normal(size=(Dn, H)) * par["sigma_gamma"][:, None]
    gamma_f = par["gamma"][:, -1:] + np.cumsum(steps, axis=1)
    post_f = (months >= d.price_change_month).astype(float)
    logit_pf = (
        par["a"][:, None, :]
        + (fourier(months) @ par["beta"].T).T[:, :, None]
        + gamma_f[:, :, None]
        + par["delta"][:, None, :] * post_f[None, :, None]
    )
    p_all = np.concatenate([par["p"], expit(logit_pf)], axis=1)  # (D, C+H, S)
    w = par["w"]                                                  # (D, S, L+1)
    cum_excl = np.cumsum(w, axis=2) - w
    at_risk = np.concatenate(
        [np.broadcast_to(d.pending_at_risk, (Dn, C, S)), np.broadcast_to(funnel_plan, (Dn, H, S))], axis=1
    ).astype(np.int64).copy()

    # ---- book state at cutoff --------------------------------------------
    acq = d.book.acq_month.to_numpy()
    cs = d.book.s.to_numpy()
    cb = d.book.b.to_numpy()
    A = np.broadcast_to(d.book.A.to_numpy(), (Dn, len(acq))).astype(np.int64).copy()
    M = np.broadcast_to(d.book.M.to_numpy(), (Dn, len(acq))).astype(float).copy()

    grid_s, grid_b = np.meshgrid(np.arange(S), np.arange(B), indexing="ij")
    grid_s, grid_b = grid_s.ravel(), grid_b.ravel()

    wf = np.zeros((Dn, H, S, len(COMPONENTS)))
    new_logos = np.zeros((Dn, H, S))
    avg_new_mrr = np.zeros((Dn, H, S))

    for h, t in enumerate(months):
        # 1. conversions landing in month t
        n_new = np.zeros((Dn, S), dtype=np.int64)
        for c in range(max(0, t - L), t + 1):
            tau = t - c
            hz = p_all[:, c, :] * w[:, :, tau] / (1 - p_all[:, c, :] * cum_excl[:, :, tau])
            hz = np.clip(hz, 0.0, 1.0)
            k_new = rs.binomial(at_risk[:, c, :], hz)
            at_risk[:, c, :] -= k_new
            n_new += k_new
        new_logos[:, h] = n_new

        # 2. split by billing term and price
        theta = par["theta"] / par["theta"].sum(-1, keepdims=True)
        counts = rs.multinomial(n_new, theta)                            # (D, S, B)
        post = float(t >= d.price_change_month)
        mu = par["nu"][:, :, None] + par["zeta"][:, None, :] + par["pi"][:, :, None] * post
        sig2 = (par["sigma_mrr"] ** 2)[:, :, None]
        mean_one = np.exp(mu + sig2 / 2)
        disp = np.expm1(sig2)
        shape = np.where(counts > 0, counts / disp, 1.0)
        new_mrr = np.where(counts > 0, rs.gamma(shape, mean_one * disp), 0.0)
        avg_new_mrr[:, h] = (theta * mean_one[:, :, :]).sum(-1)

        # 3. existing book: churn, expansion, contraction
        k = t - acq
        hz, monthly, renew = churn_hazard(par, cs, cb, k)
        begin = M.copy()
        churned = rs.binomial(A, hz)
        churn_mrr = np.where(A > 0, M * churned / np.maximum(A, 1), 0.0)
        A_surv = A - churned
        M_surv = M - churn_mrr
        e = np.exp(par["eps"][:, cs] + par["phi"][:, cs] * np.log(np.maximum(k, 1)))
        shp_e = par["conc_exp"][:, None] * np.maximum(A_surv, 1)
        exp_rate = rs.gamma(shp_e, e / shp_e)
        q = np.exp(par["rho"][:, cs] + par["eta"][:, None] * (renew & ~monthly))
        shp_q = par["conc_con"][:, None] * np.maximum(A_surv, 1)
        con_rate = np.minimum(rs.gamma(shp_q, q / shp_q), 0.95)
        live = A_surv > 0
        exp_mrr = np.where(live, M_surv * exp_rate, 0.0)
        con_mrr = np.where(live & (monthly | renew), M_surv * con_rate, 0.0)
        A = A_surv
        M = M_surv + exp_mrr - con_mrr

        # 4. waterfall by segment (one-hot aggregation over cells)
        onehot = np.eye(S)[cs]                                           # (cells, S)
        wf[:, h, :, 0] = begin @ onehot
        wf[:, h, :, 1] = new_mrr.sum(-1)
        wf[:, h, :, 2] = exp_mrr @ onehot
        wf[:, h, :, 3] = con_mrr @ onehot
        wf[:, h, :, 4] = churn_mrr @ onehot
        wf[:, h, :, 5] = wf[:, h, :, 0] + wf[:, h, :, 1] + wf[:, h, :, 2] - wf[:, h, :, 3] - wf[:, h, :, 4]

        # append this month's acquisitions as new cells
        acq = np.concatenate([acq, np.full(S * B, t)])
        cs = np.concatenate([cs, grid_s])
        cb = np.concatenate([cb, grid_b])
        A = np.concatenate([A, counts.reshape(Dn, -1)], axis=1)
        M = np.concatenate([M, new_mrr.reshape(Dn, -1)], axis=1)
        # keep the state's End equal to the waterfall End
        wf[:, h, :, 5] = M @ np.eye(S)[cs]

    assert_reconciles(wf)
    drivers = {
        "conversion_rate": p_all[:, C:, :],
        "avg_new_mrr": avg_new_mrr,
        "ndr_12m": ndr_12(par),
        "params": par,
    }
    return Forecast(months=months, waterfall=wf, new_logos=new_logos, drivers=drivers)


def assert_reconciles(wf: np.ndarray, rtol: float = 1e-9) -> None:
    """Check the roll-up identity and the Begin_t = End_{t-1} chain in every draw."""
    begin, new, exp_, con, churn, end = (wf[..., i] for i in range(6))
    resid = end - (begin + new + exp_ - con - churn)
    scale = np.maximum(np.abs(end), 1.0)
    if not np.all(np.abs(resid) / scale < rtol):
        raise AssertionError(f"Waterfall does not reconcile: max residual {np.abs(resid).max():.3g}")
    chain = begin[:, 1:] - end[:, :-1]
    if not np.all(np.abs(chain) / scale[:, 1:] < rtol):
        raise AssertionError(f"Begin != previous End: max gap {np.abs(chain).max():.3g}")


def waterfall_frame(fc: Forecast, draws: np.ndarray | None = None) -> pd.DataFrame:
    """Long table of (draw, month, segment, component, value)."""
    wf = fc.waterfall if draws is None else fc.waterfall[draws]
    Dn, H, S, K = wf.shape
    dd, hh, ss, kk = np.meshgrid(np.arange(Dn), np.arange(H), np.arange(S), np.arange(K), indexing="ij")
    return pd.DataFrame(
        {
            "draw": dd.ravel(),
            "month": fc.months[hh.ravel()],
            "period": np.array(month_label(fc.months))[hh.ravel()],
            "segment": np.array(SEGMENTS)[ss.ravel()],
            "component": np.array(COMPONENTS)[kk.ravel()],
            "value": wf.ravel(),
        }
    )


def oracle_posterior(sim, d, n=50):
    """A degenerate 'posterior' at the simulator's true parameters (n identical draws)."""
    tr, cfg = sim.truth, sim.config

    def rep(x, dims):
        x = np.asarray(x, dtype=float)
        return (("chain", "draw", *dims), np.broadcast_to(x, (1, n, *x.shape)).copy())

    ds = xr.Dataset(
        {
            "p": rep(tr["p"][: d.cutoff], ["cohort", "segment"]),
            "gamma": rep(tr["gamma"][: d.cutoff], ["cohort"]),
            "sigma_gamma": rep(tr["sigma_gamma"], []),
            "a": rep(tr["a"], ["segment"]),
            "beta": rep(tr["beta"], ["fourier"]),
            "delta": rep(tr["delta"], ["segment"]),
            "w": rep(tr["w"], ["segment", "lag"]),
            "theta": rep(tr["theta"], ["segment", "billing"]),
            "nu": rep(tr["nu"], ["segment"]),
            "zeta": rep(tr["zeta"], ["billing"]),
            "pi": rep(tr["pi"], ["segment"]),
            "sigma_mrr": rep(tr["sigma_mrr"], ["segment"]),
            "chi": rep(tr["chi"], ["segment"]),
            "lam": rep(tr["lam"], ["segment"]),
            "psi": rep(tr["psi"], ["segment"]),
            "kappa_multi": rep(tr["kappa_multi"], []),
            "eps": rep(tr["eps"], ["segment"]),
            "phi": rep(tr["phi"], ["segment"]),
            "conc_exp": rep(cfg.conc_exp, []),
            "rho": rep(tr["rho"], ["segment"]),
            "eta": rep(tr["eta"], []),
            "conc_con": rep(cfg.conc_con, []),
        }
    )
    return xr.DataTree.from_dict({"posterior": ds})


