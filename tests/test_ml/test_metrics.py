"""Tests T25.3 — métriques et graphiques ML."""

from __future__ import annotations

import numpy as np

from app.ml.metrics import (
    compute_classification_metrics,
    compute_regression_metrics,
    plot_calibration,
    plot_confusion_matrix,
    plot_pr,
    plot_roc,
)


def test_classification_metrics_binary() -> None:
    y_true = np.array([0, 0, 1, 1, 1, 0, 1, 0])
    y_pred = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    y_proba = np.array([0.1, 0.2, 0.8, 0.9, 0.4, 0.3, 0.7, 0.6])
    m = compute_classification_metrics(y_true, y_pred, y_proba)
    assert 0 <= m["accuracy"] <= 1
    assert 0 <= m["precision_weighted"] <= 1
    assert 0 <= m["recall_weighted"] <= 1
    assert 0 <= m["f1_weighted"] <= 1
    assert 0 <= m["auc_roc"] <= 1
    assert 0 <= m["auc_pr"] <= 1
    assert m["log_loss"] >= 0
    assert 0 <= m["brier"] <= 1
    assert len(m["confusion_matrix"]) == 2


def test_regression_metrics() -> None:
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.1, 1.9, 3.2, 3.8])
    m = compute_regression_metrics(y_true, y_pred)
    assert m["mae"] > 0
    assert m["rmse"] > 0
    assert m["r2"] > 0.9
    assert m["median_relative_error"] >= 0


def test_plots_smoke() -> None:
    y_true = np.array([0, 0, 1, 1, 1, 0, 1, 0])
    y_pred = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    y_proba = np.array([0.1, 0.2, 0.8, 0.9, 0.4, 0.3, 0.7, 0.6])
    assert plot_roc(y_true, y_proba) is not None
    assert plot_pr(y_true, y_proba) is not None
    assert plot_calibration(y_true, y_proba, n_bins=2) is not None
    assert plot_confusion_matrix(y_true, y_pred) is not None
