"""Bayesian structural MRR model in PyMC, built from three modular blocks.

* `add_conversion_block`   - cohort conversion p[c, s] and lag weights w[s, tau],
  fitted with exact sequential binomials on the uncensored cells only.
* `add_monetization_block` - billing-term mix and log-normal starting MRR,
  fitted from per-cell sufficient statistics.
* `add_retention_block`    - logo churn hazard, expansion and contraction rates.

The blocks share no parameters, so each can be swapped or extended alone
(macro covariates, spend saturation on the funnel, change-points, ...).
"""

from __future__ import annotations

import warnings

import arviz as az
import numpy as np
import pymc as pm
import pytensor.tensor as pt
from scipy.special import logit

from .data import ModelData
from .simulate import (
    CONTRACTION_ANCHOR,
    CONVERSION_ANCHOR,
    EXPANSION_ANCHOR,
    LAG_MEAN,
    LAG_SD,
    MONTHLY_CHURN_ANCHOR,
    NEW_MRR_ANCHOR,
    RENEWAL_CHURN_ANCHOR,
    gamma_lag_weights,
)

LAG_PRIOR = np.stack([gamma_lag_weights(m, s) for m, s in zip(LAG_MEAN, LAG_SD)])


def add_conversion_block(d: ModelData) -> None:
    # Segment anchors (PLG ~7%, SMB ~13%, MM ~19%, ENT ~24%) with a shared,
    # learned scale for how far segments may depart from them.
    sigma_a = pm.HalfNormal("sigma_a", 0.5)
    # Centred: every segment has enough cohorts to pin a_s down.
    a = pm.Normal("a", logit(CONVERSION_ANCHOR), sigma_a, dims="segment")

    beta = pm.Normal("beta", 0, 0.2, dims="fourier")

    # Non-centred Gaussian random walk on cohort drift; gamma_0 = 0.
    sigma_gamma = pm.HalfNormal("sigma_gamma", 0.05)
    eps_gamma = pm.Normal("eps_gamma", 0, 1, dims="cohort_step")
    gamma = pm.Deterministic(
        "gamma", pt.concatenate([pt.zeros(1), pt.cumsum(sigma_gamma * eps_gamma)]), dims="cohort"
    )

    # Partially pooled effect of the pricing/packaging change on conversion.
    delta_bar = pm.Normal("delta_bar", 0, 0.3)
    sigma_delta = pm.HalfNormal("sigma_delta", 0.15)
    z_delta = pm.Normal("z_delta", 0, 1, dims="segment")
    delta = pm.Deterministic("delta", delta_bar + sigma_delta * z_delta, dims="segment")

    logit_p = (
        a[None, :]
        + pt.dot(d.X_cohort, beta)[:, None]
        + gamma[:, None]
        + delta[None, :] * d.post_cohort[:, None]
    )
    p = pm.Deterministic("p", pm.math.sigmoid(logit_p), dims=("cohort", "segment"))

    # Softmax lag distribution, non-centred around the domain prior shape:
    # eta[s, tau] = log w0[s, tau] + sigma_w * z[s, tau]. Avoids the
    # boundary geometry of a Dirichlet with near-zero tail weights.
    sigma_w = pm.HalfNormal("sigma_w", 0.5)
    z_w = pm.Normal("z_w", 0, 1, dims=("segment", "lag"))
    eta_w = np.log(np.clip(LAG_PRIOR, 1e-4, None)) + sigma_w * z_w
    w = pm.Deterministic("w", pt.special.softmax(eta_w, axis=1), dims=("segment", "lag"))
    cum_excl = pt.cumsum(w, axis=1) - w
    hazard = p[:, :, None] * w[None, :, :] / (1.0 - p[:, :, None] * cum_excl[None, :, :])
    hazard = pt.clip(hazard, 1e-9, 1 - 1e-9)
    pm.Binomial(
        "conversions",
        n=d.conv_at_risk,
        p=hazard[d.conv_c, d.conv_s, d.conv_tau],
        observed=d.conv_n,
    )


def add_monetization_block(d: ModelData) -> None:
    theta = pm.Dirichlet("theta", a=np.full((4, 3), 2.0), dims=("segment", "billing"))
    pm.Multinomial("billing_obs", n=d.billing_counts.sum(axis=1), p=theta, observed=d.billing_counts)

    nu = pm.Normal("nu", np.log(NEW_MRR_ANCHOR), 0.3, dims="segment")
    zeta_c = pm.Normal("zeta_contract", [0.1, 0.2], 0.2, dims="billing_contract")
    zeta = pm.Deterministic("zeta", pt.concatenate([pt.zeros(1), zeta_c]), dims="billing")
    # Independent price-change uplift: thousands of customers per segment
    # identify it directly; a 4-group hyperprior only added divergences.
    pi = pm.Normal("pi", 0, 0.2, dims="segment")
    sigma_mrr = pm.LogNormal("sigma_mrr", np.log(0.6), 0.3, dims="segment")

    mu = nu[d.mrr_s] + zeta[d.mrr_b] + pi[d.mrr_s] * d.mrr_post
    sig = sigma_mrr[d.mrr_s]
    n, s1, s2 = d.mrr_n, d.mrr_sum_log, d.mrr_sum_log2
    # Normal log-likelihood of log(MRR) written in sufficient statistics.
    loglik = -n * pt.log(sig) - (s2 - 2 * mu * s1 + n * mu**2) / (2 * sig**2) - 0.5 * n * np.log(2 * np.pi)
    pm.Potential("log_mrr_lik", loglik.sum())


def add_retention_block(d: ModelData) -> None:
    # Logo churn: monthly billing every month, contracts only at renewal.
    chi = pm.Normal("chi", logit(MONTHLY_CHURN_ANCHOR), 0.5, dims="segment")
    lam = pm.Normal("lam", -0.2, 0.2, dims="segment")
    psi = pm.Normal("psi", logit(RENEWAL_CHURN_ANCHOR), 0.5, dims="segment")
    kappa_multi = pm.Normal("kappa_multi", 0, 0.3)
    monthly = d.ch_b == 0
    logit_h = pt.where(
        monthly,
        chi[d.ch_s] + lam[d.ch_s] * np.log(d.ch_k),
        psi[d.ch_s] + kappa_multi * (d.ch_b == 2),
    )
    pm.Binomial("churn", n=d.ch_at_risk, p=pm.math.sigmoid(logit_h), observed=d.ch_n)

    # Expansion among survivors: rate decays with tenure; Gamma noise that
    # tightens as the cell's logo count grows.
    eps = pm.Normal("eps", np.log(EXPANSION_ANCHOR), 0.5, dims="segment")
    phi = pm.Normal("phi", -0.1, 0.2, dims="segment")
    conc_exp = pm.LogNormal("conc_exp", np.log(0.5), 0.5)
    e = pt.exp(eps[d.ex_s] + phi[d.ex_s] * np.log(d.ex_k))
    shape_e = conc_exp * d.ex_A
    pm.Gamma("expansion", alpha=shape_e, beta=shape_e / e, observed=d.ex_rate)

    # Contraction: monthly every month; contracts at renewal with a bump.
    rho = pm.Normal("rho", np.log(CONTRACTION_ANCHOR), 0.5, dims="segment")
    eta = pm.Normal("eta", np.log(6.0), 0.7)
    conc_con = pm.LogNormal("conc_con", np.log(0.5), 0.5)
    q = pt.exp(rho[d.co_s] + eta * d.co_renewal_contract)
    shape_q = conc_con * d.co_A
    pm.Gamma("contraction", alpha=shape_q, beta=shape_q / q, observed=d.co_rate)


def build_model(d: ModelData) -> pm.Model:
    with pm.Model(coords=d.coords) as model:
        add_conversion_block(d)
        add_monetization_block(d)
        add_retention_block(d)
    return model


def fit(model: pm.Model, draws: int = 1000, tune: int = 1000, chains: int = 4, seed: int = 1, **kw):
    with model:
        idata = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            nuts_sampler="numpyro",
            # fresh dict per call: pm.sample mutates it
            nuts={"target_accept": 0.9, "chain_method": "parallel"},
            random_seed=seed,
            progressbar=False,
            **kw,
        )
    return idata


CORE_VARS = [
    "a", "beta", "sigma_gamma", "delta", "sigma_w", "w", "theta", "nu", "zeta_contract", "pi", "sigma_mrr",
    "chi", "lam", "psi", "kappa_multi", "eps", "phi", "conc_exp", "rho", "eta", "conc_con",
]


def check_diagnostics(idata, var_names=CORE_VARS, rhat_max=1.01, ess_min=400):
    """Return (summary, report) and warn if r_hat, ESS or divergences fail."""
    summ = az.summary(idata, var_names=var_names, kind="diagnostics")
    n_div = int(idata.sample_stats["diverging"].sum())
    report = {
        "max_r_hat": float(summ.r_hat.max()),
        "min_ess_bulk": float(summ.ess_bulk.min()),
        "min_ess_tail": float(summ.ess_tail.min()),
        "divergences": n_div,
    }
    report["passed"] = report["max_r_hat"] < rhat_max and report["min_ess_bulk"] > ess_min and n_div == 0
    if not report["passed"]:
        warnings.warn(f"Sampler diagnostics failed: {report}", stacklevel=2)
    return summ, report
