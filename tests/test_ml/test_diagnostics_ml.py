"""Tests T25.8 — diagnostics ML et non-fuite.

Référence de validation : scikit-learn exécuté indépendamment (R n'est pas
la référence adaptée aux modèles ML de cette phase ; voir spec V2 §9.1 point 5).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from app.data.models import DataDictionary, Variable
from app.diagnostics.checks_ml import check_leakage, check_overfitting
from app.ml.pipeline import build_preprocessor, cross_validate_model


def test_check_leakage_detects_perfect_correlation() -> None:
    df = pd.DataFrame({
        "y": [0, 1, 0, 1, 0, 1, 0, 1] * 10,
        "x_leak": [0, 1, 0, 1, 0, 1, 0, 1] * 10,
        "x_ok": np.random.default_rng(0).normal(size=80),
    })
    findings = check_leakage(df, target="y", predictors=["x_leak", "x_ok"])
    codes = [(f.code, f.details.get("column")) for f in findings]
    assert ("LEAKAGE_SUSPECTED", "x_leak") in codes
    assert not any(col == "x_ok" for _, col in codes)


def test_check_leakage_detects_identifier_and_post_event() -> None:
    df = pd.DataFrame({
        "id": range(100),
        "post": range(100),
        "x": np.random.default_rng(0).normal(size=100),
        "y": np.random.default_rng(1).integers(0, 2, size=100),
    })
    findings = check_leakage(df, target="y", predictors=["id", "post", "x"], post_event_columns=["post"])
    reasons = {(f.details.get("column"), f.details.get("reason")) for f in findings}
    assert ("id", "identifier") in reasons
    assert ("post", "post_event") in reasons


def test_check_overfitting() -> None:
    findings = check_overfitting(train_score=0.95, validation_score=0.70, metric_name="accuracy")
    assert len(findings) == 1
    assert findings[0].code == "OVERFITTING_SUSPECTED"
    assert findings[0].details["gap"] == 0.25
    assert findings[0].details["threshold"] == 0.15

    assert check_overfitting(train_score=0.80, validation_score=0.75) == []


def test_cross_validate_matches_sklearn_reference() -> None:
    """Validation indépendante : même pipeline/sklearn donne le même score."""
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "x1": rng.normal(size=200),
        "x2": rng.normal(size=200),
        "y": (rng.normal(size=200) > 0).astype(int),
    })
    dd = DataDictionary(
        dataset_name="t",
        n_rows=200,
        n_columns=3,
        variables={
            "x1": Variable(name="x1", dtype="numeric"),
            "x2": Variable(name="x2", dtype="numeric"),
            "y": Variable(name="y", dtype="categorical", semantic_type="binary"),
        },
        source_path="",
        file_hash="",
    )

    res = cross_validate_model(df, target="y", predictors=["x1", "x2"], model_id="logistic", task="classification", cv=3, random_state=0, data_dictionary=dd)

    # independent sklearn reference
    X = df[["x1", "x2"]]
    y = df["y"]
    pipe = Pipeline([("prep", build_preprocessor(dd, ["x1", "x2"])), ("model", LogisticRegression(max_iter=1000, random_state=0))])
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=0)
    ref = cross_validate(pipe, X, y, cv=cv, scoring={"accuracy": "accuracy"})
    ref_mean = float(np.mean(ref["test_accuracy"]))

    assert abs(res.estimates["cv_accuracy_mean"] - ref_mean) < 1e-10


def test_preprocessor_has_no_train_test_leakage() -> None:
    """Le prétraitement ne doit pas utiliser les statistiques du test."""
    np.random.default_rng(0)
    # train has small values, test has huge outlier; if test leaks into scaler, train transform differs
    train = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [0, 0, 1, 1]})
    test = pd.DataFrame({"x": [1000.0], "y": [1]})
    dd = DataDictionary(
        dataset_name="t",
        n_rows=5,
        n_columns=2,
        variables={"x": Variable(name="x", dtype="numeric"), "y": Variable(name="y", dtype="categorical")},
        source_path="",
        file_hash="",
    )
    prep = build_preprocessor(dd, ["x"])
    prep.fit(train[["x"]])
    train_scaled = prep.transform(train[["x"]])

    # fit on combined would give different scaling
    prep_leaky = build_preprocessor(dd, ["x"])
    prep_leaky.fit(pd.concat([train[["x"]], test[["x"]]]))
    train_scaled_leaky = prep_leaky.transform(train[["x"]])

    assert not np.allclose(train_scaled, train_scaled_leaky)
    # mean of train-scaled should be ~0 when fit on train only
    assert abs(float(np.mean(train_scaled))) < 1e-9
