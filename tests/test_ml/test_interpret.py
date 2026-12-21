"""Tests T25.5 — interprétabilité ML."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.ml.interpret import (
    compute_partial_dependence,
    compute_permutation_importance,
    compute_shap_values,
)


def _df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    x1 = rng.normal(size=250)
    x2 = rng.normal(size=250)
    cat = rng.choice(["a", "b"], size=250)
    y = (2 * x1 - 0.5 * x2 + (cat == "b") * 0.2 + rng.normal(scale=0.2, size=250) > 0).astype(int)
    return pd.DataFrame({"x1": x1, "x2": x2, "cat": cat, "y": y})


def test_permutation_importance() -> None:
    df = _df()
    res = compute_permutation_importance(df, target="y", predictors=["x1", "x2", "cat"], model_id="random_forest", task="classification", random_state=0, n_repeats=5)
    assert res.method == "ml_permutation_importance"
    rows = res.model_metrics["tables"]["importances"]
    assert len(rows) == 3
    # x1 should be most important
    assert rows[0]["feature"] == "x1"
    assert any("causale" in w.lower() for w in res.warnings)


def test_partial_dependence() -> None:
    df = _df()
    res = compute_partial_dependence(df, target="y", predictors=["x1", "x2", "cat"], model_id="random_forest", task="classification", feature="x1", random_state=0, grid_resolution=10)
    assert res.method == "ml_partial_dependence"
    rows = res.model_metrics["tables"]["pdp"]
    assert len(rows) == 10
    assert "partial_dependence" in rows[0]


def test_shap_values_tree_model() -> None:
    shap = pytest.importorskip("shap")
    _ = shap
    df = _df()
    res = compute_shap_values(df, target="y", predictors=["x1", "x2", "cat"], model_id="random_forest", task="classification", random_state=0, max_rows=100)
    assert res.method == "ml_shap"
    rows = res.model_metrics["tables"]["shap_importance"]
    assert len(rows) >= 3
    assert res.model_metrics["max_rows"] == 100
