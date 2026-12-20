from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from app.econometrics.r_models import run_dynamic_panel_gmm, run_heckman, run_tobit
from app.statistics.registry import get_method


def test_r_model_specs_are_engine_r() -> None:
    assert get_method("tobit")[0].engine == "r"
    assert get_method("heckman")[0].engine == "r"
    assert get_method("dynamic_panel_gmm")[0].engine == "r"


def test_tobit_runs_via_r_bridge() -> None:
    pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    n = 200
    x = rng.normal(size=n)
    y = 1.0 + 2.0 * x + rng.normal(scale=0.5, size=n)
    y = np.where(y < 0, 0.0, y)
    df = pd.DataFrame({"y": y, "x": x})
    res = run_tobit(df, "y", ["x"], left=0.0)
    assert res.method == "tobit"
    assert res.model_metrics["n_obs_used"] == 200
    # coefficient on x should be positive and reasonably close to 2
    assert res.estimates["x"] > 1.0
    assert math.isfinite(res.model_metrics["log_likelihood"])


def test_heckman_runs_via_r_bridge() -> None:
    rng = np.random.default_rng(1)
    n = 500
    z = rng.normal(size=n)
    x = rng.normal(size=n)
    u = rng.normal(size=n)
    e = 0.5 * u + rng.normal(size=n)
    sel = (0.5 + 0.8 * z + 0.3 * x + u) > 0
    y = 1.0 + 1.2 * x + e
    y_obs = np.where(sel, y, np.nan)
    df = pd.DataFrame({"selected": sel.astype(int), "y": y_obs, "x": x, "z": z})
    res = run_heckman(df, "selected", ["x", "z"], "y", ["x"], method="2step")
    assert res.method == "heckman"
    assert "x" in res.estimates
    assert math.isfinite(res.estimates["x"])
    assert res.model_metrics["sigma"] is None or math.isfinite(res.model_metrics["sigma"])


def test_dynamic_panel_gmm_runs_via_r_bridge() -> None:
    rng = np.random.default_rng(2)
    n = 60
    t = 8
    rows = []
    for i in range(n):
        yprev = rng.normal()
        for j in range(t):
            x = rng.normal()
            y = 0.5 * yprev + 0.8 * x + rng.normal() * 0.3 + (i * 0.01)
            rows.append({"entity": i, "time": j, "y": y, "x": x})
            yprev = y
    df = pd.DataFrame(rows)
    res = run_dynamic_panel_gmm(df, "entity", "time", "y", ["x"], lags=1)
    assert res.method == "dynamic_panel_gmm"
    assert res.model_metrics["n_obs_used"] > 0
    # lag coefficient should be in a reasonable range near 0.5
    lag_key = next(k for k in res.estimates if "lag" in k.lower())
    assert 0.1 < res.estimates[lag_key] < 0.9
