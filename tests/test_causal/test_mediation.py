"""Tests T24.7 — médiation et E-value."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.causal.mediation import compute_e_value, run_mediation


def test_compute_e_value_rr() -> None:
    res = compute_e_value(2.0, ci_bound=1.5, kind="RR")
    assert res["e_value_point"] > 3.4
    assert res["e_value_ci"] > 2.3
    assert "VanderWeele" in res["reference"]


def test_compute_e_value_protective() -> None:
    res = compute_e_value(0.5, ci_bound=0.8, kind="RR")
    assert res["e_value_point"] > 3.4
    assert res["e_value_ci"] > 1.8


def test_compute_e_value_ci_crosses_null() -> None:
    res = compute_e_value(1.2, ci_bound=0.9, kind="RR")
    assert res["e_value_ci"] == 1.0


def test_run_mediation() -> None:
    rng = np.random.default_rng(0)
    n = 500
    x = rng.normal(size=n)
    treatment = rng.binomial(1, 0.5, size=n).astype(float)
    mediator = 0.5 * treatment + 0.3 * x + rng.normal(scale=1.0, size=n)
    outcome = 0.4 * treatment + 0.8 * mediator + 0.2 * x + rng.normal(scale=1.0, size=n)
    df = pd.DataFrame({"treatment": treatment, "mediator": mediator, "outcome": outcome, "x": x})
    res = run_mediation(df, outcome="outcome", treatment="treatment", mediator="mediator", covariates=["x"])
    assert res.method == "mediation"
    # ACME should be positive (~0.4)
    assert res.estimates["acme"] > 0.1
    assert res.estimates["ade"] > 0.1
    assert res.estimates["total_effect"] > res.estimates["ade"]
    assert any("preuve causale" in w.lower() for w in res.warnings)
