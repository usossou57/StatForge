"""Tests T24.6 — RDD via rdrobust."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.causal.rdd import run_rdd


def _simulate(n: int = 1000, seed: int = 0, true_effect: float = 2.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, n)
    y = true_effect * (x >= 0).astype(float) + 0.5 * x + rng.normal(scale=0.5, size=n)
    return pd.DataFrame({"x": x, "y": y})


def test_rdd_recovers_effect() -> None:
    df = _simulate()
    res = run_rdd(df, outcome="y", running_variable="x", cutoff=0.0)
    assert res.method == "rdd"
    assert abs(res.estimates["rdd_effect_robust"] - 2.0) < 0.3
    lo, hi = res.confidence_intervals["rdd_effect_robust"]
    assert lo < 2.0 < hi
    assert any("manipulation" in w.lower() for w in res.warnings)
    assert any("preuve causale" in w.lower() for w in res.warnings)
    assert res.model_metrics["bandwidth_left"] > 0
