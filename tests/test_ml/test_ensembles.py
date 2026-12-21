"""Tests T25.7 — ensembles ML."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.ml.ensembles import run_bagging, run_stacking


def _df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    x1 = rng.normal(size=300)
    x2 = rng.normal(size=300)
    y = (x1 - 0.8 * x2 + rng.normal(scale=0.3, size=300) > 0).astype(int)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})


def test_stacking() -> None:
    df = _df()
    res = run_stacking(df, target="y", predictors=["x1", "x2"], base_model_ids=["logistic", "decision_tree"], final_model_id="logistic", task="classification", cv=3, random_state=0)
    assert res.method == "ml_stacking"
    assert res.estimates["test_accuracy"] > 0.7
    assert res.p_values == {}


def test_bagging() -> None:
    df = _df()
    res = run_bagging(df, target="y", predictors=["x1", "x2"], model_id="decision_tree", task="classification", n_estimators=10, random_state=0)
    assert res.method == "ml_bagging"
    assert res.estimates["test_accuracy"] > 0.7
    assert any("causale" in w.lower() for w in res.warnings)
