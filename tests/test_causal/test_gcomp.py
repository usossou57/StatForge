"""Tests T24.4 — g-computation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.causal.gcomp import run_g_computation


def _simulate(n: int = 1000, seed: int = 42, true_ate: float = 2.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    p = 1 / (1 + np.exp(-(0.8 * x1 - 0.5 * x2)))
    t = rng.binomial(1, p)
    y = true_ate * t + 1.5 * x1 - 0.8 * x2 + rng.normal(scale=1.0, size=n)
    return pd.DataFrame({"t": t, "y": y, "x1": x1, "x2": x2})


def test_g_computation_recovers_ate() -> None:
    df = _simulate()
    res = run_g_computation(df, treatment="t", outcome="y", covariates=["x1", "x2"], family="gaussian")
    assert res.method == "g_computation"
    assert abs(res.estimates["ate"] - 2.0) < 0.3
    assert abs(res.estimates["att"] - 2.0) < 0.4
    lo, hi = res.confidence_intervals["ate"]
    assert lo < 2.0 < hi
    assert any("preuve causale" in w.lower() for w in res.warnings)
    assert any("confusion" in w.lower() for w in res.warnings)


def test_g_computation_binomial() -> None:
    rng = np.random.default_rng(1)
    n = 1500
    x1 = rng.normal(size=n)
    t = rng.binomial(1, 0.5, size=n)
    logits = -0.5 + 1.0 * t + 0.8 * x1
    y = rng.binomial(1, 1 / (1 + np.exp(-logits)))
    df = pd.DataFrame({"t": t, "y": y, "x1": x1})
    res = run_g_computation(df, treatment="t", outcome="y", covariates=["x1"], family="binomial")
    # risk difference should be positive
    assert res.estimates["ate"] > 0.05
    assert res.estimates["ate"] < 0.5
