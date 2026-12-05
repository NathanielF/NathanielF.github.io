"""Fast tests: no MCMC. The rollup is driven by an 'oracle' posterior built
from the simulator's true parameters."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mrr_rollup import export  # noqa: E402
from mrr_rollup.backtest import funnel_plan, truth_waterfall  # noqa: E402
from mrr_rollup.baseline import heuristic_forecast  # noqa: E402
from mrr_rollup.data import prepare  # noqa: E402
from mrr_rollup.rollup import COMPONENTS, assert_reconciles, forecast, oracle_posterior  # noqa: E402
from mrr_rollup.simulate import MAX_LAG, simulate  # noqa: E402

CUTOFF, H = 30, 12


@pytest.fixture(scope="module")
def sim():
    return simulate()


@pytest.fixture(scope="module")
def data(sim):
    return prepare(sim, CUTOFF)


def test_simulator_reconciles(sim):
    a = sim.mrr_actuals
    resid = a.begin + a.new + a.expansion - a.contraction - a.churn - a["end"]
    assert np.abs(resid).max() < 1e-6
    chain = a.groupby("segment")["end"].shift(1) - a.begin
    assert np.nanmax(np.abs(chain)) < 1e-6


def test_censoring(data):
    # no observed conversion cell lands at or after the cutoff
    assert np.all(data.conv_c + data.conv_tau < CUTOFF)
    # the most recent cohort is seen only at lag 0
    last = data.conv_c == CUTOFF - 1
    assert set(data.conv_tau[last]) == {0}
    assert data.pending_next_lag[-1] == 1
    assert data.pending_next_lag[0] == MAX_LAG + 1
    assert np.all(data.conv_at_risk >= data.conv_n)


def test_book_matches_actuals(data):
    book_end = data.book.groupby("s").M.sum().to_numpy()
    np.testing.assert_allclose(book_end, data.end_mrr, rtol=1e-9)


def test_rollup_reconciles_every_draw(sim, data):
    idata = oracle_posterior(sim, data)
    fc = forecast(idata, data, funnel_plan(sim, CUTOFF, CUTOFF + H), n_draws=50)
    assert fc.waterfall.shape == (50, H, 4, len(COMPONENTS))
    assert_reconciles(fc.waterfall)
    # first Begin equals the actual End at the cutoff
    np.testing.assert_allclose(fc.waterfall[:, 0, :, 0], np.broadcast_to(data.end_mrr, (50, 4)), rtol=1e-9)


def test_assert_reconciles_catches_breaks(sim, data):
    idata = oracle_posterior(sim, data, n=5)
    fc = forecast(idata, data, funnel_plan(sim, CUTOFF, CUTOFF + H), n_draws=5)
    broken = fc.waterfall.copy()
    broken[0, 3, 1, 2] += 1000.0
    with pytest.raises(AssertionError):
        assert_reconciles(broken)


def test_oracle_forecast_is_close(sim, data):
    """With the true parameters, horizon-end total MRR is within ~5% of truth."""
    idata = oracle_posterior(sim, data, n=200)
    fc = forecast(idata, data, funnel_plan(sim, CUTOFF, CUTOFF + H), n_draws=200)
    truth = truth_waterfall(sim, CUTOFF, CUTOFF + H)[..., -1].sum(-1)
    med = np.median(fc.total("end"), axis=0)
    assert np.all(np.abs(med / truth - 1) < 0.05)


def test_exports_reconcile(sim, data):
    idata = oracle_posterior(sim, data, n=100)
    fc = forecast(idata, data, funnel_plan(sim, CUTOFF, CUTOFF + H), n_draws=100)
    chk = export.check_export(export.waterfall_long(fc), export.scenarios(fc))
    assert chk["mean_max_residual"] < 1e-3
    assert chk["scenario_max_residual"] < 1e-3


def test_baseline_shape_and_identity(sim):
    b = heuristic_forecast(sim, CUTOFF, funnel_plan(sim, CUTOFF, CUTOFF + H))
    assert b.shape == (H, 4, 6)
    assert_reconciles(b[None])


def test_default_config_unaffected_by_scenario_switches(sim):
    from mrr_rollup.simulate import SimConfig, squeeze_config
    again = simulate(SimConfig())
    np.testing.assert_allclose(again.mrr_actuals["end"], sim.mrr_actuals["end"])
    # The squeeze is a different simulated world (Poisson draws consume a
    # variable number of random numbers), but it must still reconcile.
    sq = simulate(squeeze_config())
    a = sq.mrr_actuals
    assert np.abs(a.begin + a.new + a.expansion - a.contraction - a.churn - a["end"]).max() < 1e-6
    promo = sq.new_customers[sq.new_customers.acq_month.between(24, 29) & (sq.new_customers.segment != "PLG")]
    assert (promo.billing == "annual").mean() > 0.8
