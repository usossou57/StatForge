from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.econometrics.iv import run_iv_2sls, run_iv_gmm, run_iv_liml
from app.errors import InvalidMethodInputError

BENCH = json.loads(Path("tests/benchmarks/iv_2sls.json").read_text(encoding="utf-8"))


def _df() -> pd.DataFrame:
    return pd.read_csv("tests/benchmarks/data/iv_data.csv")


def test_iv_2sls_matches_r_reference() -> None:
    df = _df()
    res = run_iv_2sls(df, "y", ["x_endog"], ["z1", "z2"], exogenous=["ex1"], cov_type="unadjusted")
    assert res.method == "iv_2sls"
    ref = BENCH["expected"]
    # coefficients (R names (Intercept) -> our 'const')
    assert math.isclose(res.estimates["const"], ref["coefficients"]["(Intercept)"], rel_tol=1e-6, abs_tol=1e-9)
    assert math.isclose(res.estimates["x_endog"], ref["coefficients"]["x_endog"], rel_tol=1e-6, abs_tol=1e-9)
    assert math.isclose(res.estimates["ex1"], ref["coefficients"]["ex1"], rel_tol=1e-6, abs_tol=1e-9)
    # standard errors
    assert math.isclose(res.standard_errors["x_endog"], ref["std_errors"]["x_endog"], rel_tol=1e-6, abs_tol=1e-9)
    # Sargan / Wu-Hausman
    assert res.model_metrics["sargan"] is not None
    assert math.isclose(res.model_metrics["sargan"]["statistic"], ref["sargan_stat"], rel_tol=1e-6, abs_tol=1e-9)
    assert math.isclose(res.model_metrics["sargan"]["p_value"], ref["sargan_p"], rel_tol=1e-6, abs_tol=1e-9)
    assert res.model_metrics["wu_hausman"] is not None
    assert math.isclose(res.model_metrics["wu_hausman"]["statistic"], ref["wu_hausman_stat"], rel_tol=1e-6, abs_tol=1e-9)
    # first stage
    fs = res.model_metrics["first_stage"]["x_endog"]
    assert fs["f_statistic"] is not None
    assert fs["f_statistic"] > 10
    assert res.diagnostics == []  # no weak instrument


def test_iv_liml_runs() -> None:
    df = _df()
    res = run_iv_liml(df, "y", ["x_endog"], ["z1", "z2"], exogenous=["ex1"], cov_type="unadjusted")
    assert res.method == "iv_liml"
    assert math.isfinite(res.estimates["x_endog"])
    # LIML should be close to 2SLS on this strong-instrument dataset
    ref = BENCH["expected"]["coefficients"]["x_endog"]
    assert math.isclose(res.estimates["x_endog"], ref, rel_tol=5e-2, abs_tol=1e-2)
    assert res.model_metrics["sargan"] is not None
    assert res.model_metrics["first_stage"]["x_endog"]["f_statistic"] > 10


def test_iv_gmm_runs_and_reports_hansen_j() -> None:
    df = _df()
    res = run_iv_gmm(df, "y", ["x_endog"], ["z1", "z2"], exogenous=["ex1"], cov_type="robust")
    assert res.method == "iv_gmm"
    assert math.isfinite(res.estimates["x_endog"])
    # GMM reports Hansen J, not Sargan
    assert res.model_metrics["j_stat_hansen"] is not None
    assert res.model_metrics["j_stat_hansen"]["p_value"] is not None
    assert res.model_metrics["sargan"] is None


def test_weak_instrument_flag() -> None:
    rng = np.random.default_rng(42)
    n = 300
    z_weak = rng.normal(size=n)
    e = rng.normal(size=n)
    v = rng.normal(size=n)
    x = 0.01 * z_weak + v  # very weak instrument
    y = 1.0 + 2.0 * x + e + 0.5 * v
    df = pd.DataFrame({"y": y, "x": x, "z_weak": z_weak})
    res = run_iv_2sls(df, "y", ["x"], ["z_weak"], cov_type="unadjusted")
    codes = [d.code for d in res.diagnostics]
    assert "WEAK_INSTRUMENT" in codes
    fs = res.model_metrics["first_stage"]["x"]
    assert fs["f_statistic"] is not None
    assert fs["f_statistic"] < 10


def test_iv_rejects_underidentified() -> None:
    df = _df()
    with pytest.raises(InvalidMethodInputError, match="sous-identifié"):
        run_iv_2sls(df, "y", ["x_endog", "ex1"], ["z1"], cov_type="unadjusted")


def test_iv_rejects_missing_column() -> None:
    df = _df()
    with pytest.raises(InvalidMethodInputError, match="manquantes"):
        run_iv_2sls(df, "y", ["nope"], ["z1"], exogenous=["ex1"])
