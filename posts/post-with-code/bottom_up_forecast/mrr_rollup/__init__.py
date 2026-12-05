"""Bayesian structural MRR roll-up for a multi-segment SaaS funnel."""

import os

# Let NumPyro run NUTS chains in parallel on CPU (must be set before JAX loads).
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

from .data import ModelData, prepare
from .model import build_model, check_diagnostics, fit
from .rollup import COMPONENTS, Forecast, assert_reconciles, forecast
from .simulate import BILLING, SEGMENTS, SimConfig, SimResult, simulate

__all__ = [
    "BILLING", "COMPONENTS", "Forecast", "ModelData", "SEGMENTS", "SimConfig", "SimResult",
    "assert_reconciles", "build_model", "check_diagnostics", "fit", "forecast", "prepare", "simulate",
]
