"""Tests T25.4 — recherche d'hyperparamètres."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.errors import InvalidMethodInputError
from app.ml.tuning import PARAM_GRIDS, tune_hyperparameters


def _df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    x1 = rng.normal(size=200)
    x2 = rng.normal(size=200)
    y = (x1 - x2 + rng.normal(scale=0.3, size=200) > 0).astype(int)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})


def test_tune_hyperparameters_returns_best_params() -> None:
    df = _df()
    res = tune_hyperparameters(df, target="y", predictors=["x1", "x2"], model_id="logistic", task="classification", n_iter=4, cv=3, random_state=0, timeout=60)
    assert res.method == "ml_tuning"
    assert "best_cv_score" in res.estimates
    assert "C" in res.model_metrics["best_params"]
    assert res.model_metrics["n_iter"] == 4
    assert res.model_metrics["cv"] == 3
    assert res.model_metrics["timeout_seconds"] == 60
    assert any("causale" in w.lower() for w in res.warnings)


def test_tune_rejects_unknown_model() -> None:
    df = _df()
    with pytest.raises(InvalidMethodInputError, match="grille"):
        tune_hyperparameters(df, target="y", predictors=["x1", "x2"], model_id="unknown", task="classification", n_iter=2, cv=3, random_state=0)


def test_grids_cover_catalog() -> None:
    from app.ml.models import MODEL_CATALOG

    assert set(PARAM_GRIDS.keys()) == set(MODEL_CATALOG.keys())
