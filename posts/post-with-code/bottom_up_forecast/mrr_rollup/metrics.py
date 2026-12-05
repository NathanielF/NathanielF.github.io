"""Forecast scores, ported to NumPy from ``numpyro_forecast`` (metrics.py, evaluate.py).

``pred`` always carries the sample axis first; ``truth`` matches ``pred.shape[1:]``.
A point forecast is passed with a sample axis of length 1, for which CRPS
reduces to the absolute error.
"""

from __future__ import annotations

import numpy as np


def crps_empirical(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """CRPS = E|X - y| - 0.5 E|X - X'|, via the sorted-sample identity."""
    pred = np.asarray(pred, dtype=float)
    n = pred.shape[0]
    abs_err = np.abs(pred - truth).mean(axis=0)
    if n == 1:
        return abs_err
    srt = np.sort(pred, axis=0)
    diff = srt[1:] - srt[:-1]
    i = np.arange(1, n)
    weight = ((i / n) * ((n - i) / n)).reshape((n - 1,) + (1,) * (diff.ndim - 1))
    return abs_err - (diff * weight).sum(axis=0)


def coverage(pred: np.ndarray, truth: np.ndarray, alpha: float = 0.9) -> np.ndarray:
    """Indicator that truth falls inside the central ``alpha`` interval."""
    tail = (1 - alpha) / 2
    lo = np.quantile(pred, tail, axis=0)
    hi = np.quantile(pred, 1 - tail, axis=0)
    return ((truth >= lo) & (truth <= hi)).astype(float)


def point(pred: np.ndarray) -> np.ndarray:
    """Posterior median as the point forecast (sample axis first)."""
    return np.median(pred, axis=0)


def wape(pred: np.ndarray, truth: np.ndarray) -> float:
    return float(np.abs(point(pred) - truth).sum() / np.abs(truth).sum())


def mape(pred: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean(np.abs(point(pred) - truth) / np.abs(truth)))
