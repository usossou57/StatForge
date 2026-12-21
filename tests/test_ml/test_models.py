"""Tests T25.2 — modèles supervisés."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.errors import InvalidMethodInputError
from app.ml.models import MODEL_CATALOG, run_ml_model


def _df_classification(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    cat = rng.choice(["a", "b"], size=n)
    y = ((x1 - 0.5 * x2 + (cat == "b") * 0.8 + rng.normal(scale=0.3, size=n)) > 0).astype(int)
    return pd.DataFrame({"x1": x1, "x2": x2, "cat": cat, "y": y})


def _df_regression(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = 2 * x1 - x2 + rng.normal(scale=0.2, size=n)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})


def test_run_ml_model_classification() -> None:
    df = _df_classification()
    res = run_ml_model(df, target="y", predictors=["x1", "x2", "cat"], model_id="logistic", task="classification", random_state=0)
    assert res.method == "ml_supervised"
    assert res.p_values == {}
    assert any("causale" in w.lower() for w in res.warnings)
    assert 0.7 <= res.estimates["test_accuracy"] <= 1.0
    assert "test_f1_weighted" in res.estimates
    assert res.model_metrics["model_id"] == "logistic"
    assert res.model_metrics["n_test"] > 0


def test_run_ml_model_regression() -> None:
    df = _df_regression()
    res = run_ml_model(df, target="y", predictors=["x1", "x2"], model_id="linear", task="regression", random_state=0)
    assert res.estimates["test_r2"] > 0.8
    assert res.estimates["test_rmse"] < 1.0


def test_unknown_model_rejected() -> None:
    df = _df_regression()
    with pytest.raises(InvalidMethodInputError, match="inconnu"):
        run_ml_model(df, target="y", predictors=["x1", "x2"], model_id="xgboost", task="regression", random_state=0)


def test_catalog_contains_expected_models() -> None:
    expected = {"logistic", "linear", "decision_tree", "random_forest", "gradient_boosting", "svm", "knn", "naive_bayes", "mlp_small"}
    assert expected.issubset(set(MODEL_CATALOG.keys()))
