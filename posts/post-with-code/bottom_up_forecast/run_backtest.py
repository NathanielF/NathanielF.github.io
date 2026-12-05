"""Rolling-origin backtest: Bayesian roll-up vs fixed heuristic.

Writes outputs/backtest_scores.csv, backtest_diagnostics.csv and
backtest_paths.csv, which the post reads. Takes roughly 25-40 minutes on a
laptop CPU (four MCMC fits).

    ~/mambaforge/envs/mrr_rollup/bin/python run_backtest.py
"""

from pathlib import Path

from mrr_rollup.backtest import run_backtest
from mrr_rollup.simulate import simulate

OUT = Path(__file__).parent / "outputs"

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    sim = simulate()
    scores, diags, paths = run_backtest(sim, origins=(27, 30, 33, 36), horizon=12, draws=500, tune=1000)
    scores.to_csv(OUT / "backtest_scores.csv", index=False)
    diags.to_csv(OUT / "backtest_diagnostics.csv", index=False)
    paths.to_csv(OUT / "backtest_paths.csv", index=False)
    print(diags)
    print(scores.groupby(["target", "model", "segment"])[["wape", "crps_rel", "cov80", "cov90"]].mean().round(3))
