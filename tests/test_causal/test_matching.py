"""Tests T24.3 — appariement sur score de propension et IPTW."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.causal.matching import run_iptw, run_propensity_matching


def _simulate(n: int = 800, seed: int = 42, true_ate: float = 2.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    p = 1 / (1 + np.exp(-(0.8 * x1 - 0.5 * x2)))
    t = rng.binomial(1, p)
    y = true_ate * t + 1.5 * x1 - 0.8 * x2 + rng.normal(scale=1.0, size=n)
    return pd.DataFrame({"t": t, "y": y, "x1": x1, "x2": x2})


def test_matching_returns_ate_att_and_balance() -> None:
    df = _simulate()
    res = run_propensity_matching(df, treatment="t", outcome="y", covariates=["x1", "x2"], caliper=0.2, ratio=1, random_state=0)
    assert res.method == "propensity_matching"
    assert "att" in res.estimates
    assert "ate" in res.estimates
    assert abs(res.estimates["att"] - 2.0) < 0.5
    assert abs(res.estimates["ate"] - 2.0) < 0.5
    assert "att" in res.confidence_intervals
    assert "ate" in res.confidence_intervals
    lo, hi = res.confidence_intervals["att"]
    assert lo < res.estimates["att"] < hi
    tables = res.model_metrics["tables"]
    assert "balance_before" in tables
    assert "balance_after" in tables
    assert len(tables["balance_before"]) == 2
    # warnings contain identification assumptions
    assert any("confusion" in w.lower() for w in res.warnings)
    assert any("preuve causale" in w.lower() for w in res.warnings)


def test_iptw_returns_ate_att_and_balance() -> None:
    df = _simulate()
    res = run_iptw(df, treatment="t", outcome="y", covariates=["x1", "x2"], stabilized=True, random_state=0)
    assert res.method == "iptw"
    assert abs(res.estimates["ate"] - 2.0) < 0.4
    assert abs(res.estimates["att"] - 2.0) < 0.6
    assert res.confidence_intervals["ate"] is not None
    tables = res.model_metrics["tables"]
    assert "balance_before" in tables
    assert "balance_after" in tables
    # balance should improve on average
    before = pd.DataFrame(tables["balance_before"])["abs_smd"].mean()
    after = pd.DataFrame(tables["balance_after"])["abs_smd"].mean()
    assert after <= before + 0.05
    assert any("preuve causale" in w.lower() for w in res.warnings)


def test_iptw_trim() -> None:
    df = _simulate()
    res = run_iptw(df, treatment="t", outcome="y", covariates=["x1", "x2"], stabilized=True, trim=0.05, random_state=0)
    assert res.model_metrics["trim"]["trim"] == 0.05
    assert res.model_metrics["trim"]["n_trimmed"] >= 0
    assert abs(res.estimates["ate"] - 2.0) < 0.6
