"""Tests T25.6 — déséquilibre de classes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.ml.imbalance import (
    apply_resampling,
    detect_class_imbalance,
    tune_decision_threshold,
)


def test_detect_class_imbalance() -> None:
    y = pd.Series([0] * 95 + [1] * 5)
    res = detect_class_imbalance(y)
    assert res["is_imbalanced"] is True
    assert res["minority_proportion"] == 0.05
    codes = [d.code for d in res["diagnostics"]]
    assert "CLASS_IMBALANCE" in codes


def test_detect_class_imbalance_balanced() -> None:
    y = pd.Series([0] * 50 + [1] * 50)
    res = detect_class_imbalance(y)
    assert res["is_imbalanced"] is False
    assert res["diagnostics"] == []


def test_apply_resampling_smote() -> None:
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x1": rng.normal(size=100), "x2": rng.normal(size=100)})
    y = pd.Series([0] * 90 + [1] * 10)
    _X_res, y_res = apply_resampling(X, y, method="smote", random_state=0)
    assert len(y_res) > len(y)
    assert pd.Series(y_res).value_counts().min() == pd.Series(y_res).value_counts().max()


def test_apply_resampling_undersample() -> None:
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x1": rng.normal(size=100), "x2": rng.normal(size=100)})
    y = pd.Series([0] * 90 + [1] * 10)
    _X_res, y_res = apply_resampling(X, y, method="undersample", random_state=0)
    assert len(y_res) < len(y)
    assert pd.Series(y_res).value_counts().iloc[0] == pd.Series(y_res).value_counts().iloc[1]


def test_tune_decision_threshold() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_proba = np.array([0.1, 0.2, 0.6, 0.4, 0.45, 0.8, 0.9, 0.55])
    res = tune_decision_threshold(y_true, y_proba, metric="f1")
    assert 0.05 <= res["best_threshold"] <= 0.95
    assert 0 <= res["best_score"] <= 1
    assert res["metric"] == "f1"
    assert "validation" in res["note"].lower()
