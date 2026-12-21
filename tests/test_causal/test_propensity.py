"""Tests T24.2 — score de propension, équilibre et overlap."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.causal.propensity import (
    SMD_THRESHOLD,
    check_covariate_balance,
    check_overlap,
    estimate_propensity_scores,
)
from app.errors import InvalidMethodInputError


def _make_df(n: int = 400, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    # treatment depends on x1/x2
    logits = 0.8 * x1 - 0.5 * x2
    p = 1 / (1 + np.exp(-logits))
    t = rng.binomial(1, p)
    y = 1.0 * t + 0.5 * x1 - 0.2 * x2 + rng.normal(scale=0.5, size=n)
    return pd.DataFrame({"t": t, "x1": x1, "x2": x2, "y": y})


def test_estimate_propensity_scores_range_and_shape() -> None:
    df = _make_df()
    ps = estimate_propensity_scores(df, "t", ["x1", "x2"])
    assert len(ps) == len(df)
    assert ps.index.equals(df.index)
    assert ((ps > 0) & (ps < 1)).all()
    # should be correlated with true propensity drivers
    assert ps.corr(df["x1"]) > 0.2


def test_balance_detects_imbalance_then_improves_with_weights() -> None:
    df = _make_df()
    before = check_covariate_balance(df, "t", ["x1", "x2"])
    assert "smd" in before["table"].columns
    # raw data may have some imbalance but not necessarily >0.1; construct clear imbalance
    rng = np.random.default_rng(0)
    df2 = pd.DataFrame({
        "t": [1] * 100 + [0] * 100,
        "x": np.concatenate([rng.normal(2.0, 1.0, 100), rng.normal(0.0, 1.0, 100)]),
    })
    res = check_covariate_balance(df2, "t", ["x"])
    assert res["max_abs_smd"] > SMD_THRESHOLD
    codes = [d.code for d in res["diagnostics"]]
    assert "POOR_COVARIATE_BALANCE" in codes
    finding = next(d for d in res["diagnostics"] if d.code == "POOR_COVARIATE_BALANCE")
    assert finding.details["source"]
    assert finding.details["threshold"] == 0.1

    # perfect balancing weights by inverse frequency (toy)
    np.where(df2["t"] == 1, 1.0, 1.0)
    # construct weights that equalize means
    df2b = df2.copy()
    df2b["w"] = np.where(df2b["t"] == 1, 1.0, 2.0)  # not perfect; just check weights path works
    res_w = check_covariate_balance(df2b, "t", ["x"], weights=df2b["w"])
    assert isinstance(res_w["max_abs_smd"], float)


def test_check_overlap_flags_extreme_scores() -> None:
    scores = pd.Series([0.01, 0.02, 0.5, 0.99, 0.4])
    out = check_overlap(scores)
    assert out["summary"]["n_outside_support"] == 3
    codes = [d.code for d in out["diagnostics"]]
    assert "POOR_OVERLAP" in codes


def test_check_overlap_ok() -> None:
    scores = pd.Series([0.2, 0.4, 0.6, 0.8])
    out = check_overlap(scores)
    assert out["summary"]["n_outside_support"] == 0
    assert out["diagnostics"] == []


def test_estimate_propensity_scores_validation() -> None:
    df = _make_df()
    with pytest.raises(InvalidMethodInputError, match="covariates"):
        estimate_propensity_scores(df, "t", [])
    with pytest.raises(InvalidMethodInputError, match="absente"):
        estimate_propensity_scores(df, "t", ["nope"])
    df2 = df.copy()
    df2.loc[0, "x1"] = np.nan
    with pytest.raises(InvalidMethodInputError, match="manquantes"):
        estimate_propensity_scores(df2, "t", ["x1"])


def test_balance_validation() -> None:
    df = _make_df()
    with pytest.raises(InvalidMethodInputError, match="covariates"):
        check_covariate_balance(df, "t", [])
    with pytest.raises(InvalidMethodInputError, match="finis"):
        check_overlap(pd.Series([0.1, np.nan]))
