"""Rolling-origin (expanding-window) backtest: Bayesian roll-up vs heuristic.

Windows follow ``numpyro_forecast.evaluate._expanding_windows``: every fit
uses months ``[0, t1)`` and forecasts ``[t1, t1 + horizon)``. Both models
receive the realised funnel volumes as their "plan", so the comparison
isolates conversion, monetization and retention skill.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import metrics
from .baseline import heuristic_forecast
from .data import prepare
from .model import build_model, check_diagnostics, fit
from .rollup import COMPONENTS, forecast
from .simulate import SEGMENTS, SimResult


def expanding_windows(duration: int, min_train: int, horizon: int, stride: int):
    for t1 in range(min_train, duration - horizon + 1, stride):
        yield 0, t1, t1 + horizon


def funnel_plan(sim: SimResult, t1: int, t2: int) -> np.ndarray:
    f = sim.funnel[(sim.funnel.month >= t1) & (sim.funnel.month < t2)]
    return f.pivot(index="month", columns="segment", values="volume")[SEGMENTS].to_numpy()


def truth_waterfall(sim: SimResult, t1: int, t2: int) -> np.ndarray:
    a = sim.mrr_actuals[(sim.mrr_actuals.month >= t1) & (sim.mrr_actuals.month < t2)]
    out = np.zeros((t2 - t1, len(SEGMENTS), len(COMPONENTS)))
    for s, seg in enumerate(SEGMENTS):
        out[:, s] = a[a.segment == seg].sort_values("month")[COMPONENTS].to_numpy()
    return out


def score(pred: np.ndarray, truth: np.ndarray, model: str, origin: int, target: str) -> list[dict]:
    """pred: (sample, H, S); truth: (H, S). Rows per segment and for the total."""
    rows = []
    series = {seg: (pred[:, :, s], truth[:, s]) for s, seg in enumerate(SEGMENTS)}
    series["Total"] = (pred.sum(-1), truth.sum(-1))
    probabilistic = pred.shape[0] > 1
    for seg, (p, y) in series.items():
        crps = metrics.crps_empirical(p, y)
        rows.append(
            {
                "model": model, "origin": origin, "target": target, "segment": seg,
                "wape": metrics.wape(p, y), "mape": metrics.mape(p, y),
                "crps": float(crps.mean()),
                "crps_rel": float((crps / y).mean()),
                "cov80": float(metrics.coverage(p, y, 0.8).mean()) if probabilistic else np.nan,
                "cov90": float(metrics.coverage(p, y, 0.9).mean()) if probabilistic else np.nan,
            }
        )
    return rows


def run_backtest(sim: SimResult, origins=(27, 30, 33, 36), horizon: int = 12,
                 draws: int = 500, tune: int = 1000, n_fc_draws: int = 1000):
    score_rows, diag_rows, paths = [], [], []
    for t1 in origins:
        t2 = t1 + horizon
        d = prepare(sim, t1)
        idata = fit(build_model(d), draws=draws, tune=tune)
        _, rep = check_diagnostics(idata)
        diag_rows.append({"origin": t1, **rep})
        plan = funnel_plan(sim, t1, t2)
        fc = forecast(idata, d, plan, n_draws=n_fc_draws)
        base = heuristic_forecast(sim, t1, plan)
        truth = truth_waterfall(sim, t1, t2)
        for comp in ["end", "new"]:
            i = COMPONENTS.index(comp)
            score_rows += score(fc.waterfall[..., i], truth[..., i], "bayesian", t1, comp)
            score_rows += score(base[None, ..., i], truth[..., i], "heuristic", t1, comp)
        tot = fc.total("end")
        paths.append(
            pd.DataFrame(
                {
                    "origin": t1, "month": fc.months,
                    "p10": np.quantile(tot, 0.1, axis=0), "p50": np.quantile(tot, 0.5, axis=0),
                    "p90": np.quantile(tot, 0.9, axis=0),
                    "heuristic": base[..., COMPONENTS.index("end")].sum(-1),
                    "actual": truth[..., COMPONENTS.index("end")].sum(-1),
                }
            )
        )
    return pd.DataFrame(score_rows), pd.DataFrame(diag_rows), pd.concat(paths, ignore_index=True)
