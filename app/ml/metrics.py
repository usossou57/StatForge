"""Métriques et graphiques ML (Phase 25 T25.3)."""

from __future__ import annotations

from typing import Any

import numpy as np

from app.errors import DependencyMissingError, InvalidMethodInputError


def _as_1d_array(values: Any, name: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 1:
        arr = arr.ravel()
    if arr.size == 0:
        raise InvalidMethodInputError(f"Le paramètre '{name}' ne doit pas être vide.")
    return arr


def compute_classification_metrics(
    y_true: Any,
    y_pred: Any,
    y_proba: Any | None = None,
    *,
    positive_label: Any = 1,
) -> dict[str, Any]:
    """Calcule les métriques de classification.

    Args:
        y_true: Vérités terrain.
        y_pred: Prédictions de classe.
        y_proba: Probabilités (n_samples,) pour binaire ou (n_samples, n_classes).
        positive_label: Label positif pour les métriques binaires.

    Returns:
        Dictionnaire de métriques.
    """
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        brier_score_loss,
        confusion_matrix,
        f1_score,
        log_loss,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    yt = _as_1d_array(y_true, "y_true")
    yp = _as_1d_array(y_pred, "y_pred")
    if len(yt) != len(yp):
        raise InvalidMethodInputError("y_true et y_pred doivent avoir la même longueur.")

    labels = np.unique(yt)
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(yt, yp)),
        "precision_weighted": float(precision_score(yt, yp, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(yt, yp, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(yt, yp, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(yt, yp).tolist(),
        "labels": [str(x) for x in labels],
    }

    if y_proba is not None:
        proba = np.asarray(y_proba)
        if proba.ndim == 1:
            # binary probabilities for positive class
            if len(proba) != len(yt):
                raise InvalidMethodInputError("y_proba doit avoir la même longueur que y_true.")
            y_bin = (yt == positive_label).astype(int)
            metrics["auc_roc"] = float(roc_auc_score(y_bin, proba))
            metrics["auc_pr"] = float(average_precision_score(y_bin, proba))
            metrics["log_loss"] = float(log_loss(y_bin, np.vstack([1 - proba, proba]).T, labels=[0, 1]))
            metrics["brier"] = float(brier_score_loss(y_bin, proba))
        else:
            if proba.shape[0] != len(yt):
                raise InvalidMethodInputError("y_proba doit avoir la même longueur que y_true.")
            if len(labels) == 2:
                # assume column 1 is positive class
                pos_col = 1 if proba.shape[1] > 1 else 0
                y_bin = (yt == positive_label).astype(int)
                p_pos = proba[:, pos_col]
                metrics["auc_roc"] = float(roc_auc_score(y_bin, p_pos))
                metrics["auc_pr"] = float(average_precision_score(y_bin, p_pos))
                metrics["log_loss"] = float(log_loss(yt, proba, labels=labels))
                metrics["brier"] = float(brier_score_loss(y_bin, p_pos))
            else:
                metrics["auc_roc_ovr_weighted"] = float(roc_auc_score(yt, proba, multi_class="ovr", average="weighted"))
                metrics["log_loss"] = float(log_loss(yt, proba, labels=labels))

    return metrics


def compute_regression_metrics(y_true: Any, y_pred: Any) -> dict[str, float]:
    """Calcule les métriques de régression."""
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    yt = _as_1d_array(y_true, "y_true").astype(float)
    yp = _as_1d_array(y_pred, "y_pred").astype(float)
    if len(yt) != len(yp):
        raise InvalidMethodInputError("y_true et y_pred doivent avoir la même longueur.")

    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    denom = np.where(np.abs(yt) < 1e-12, np.nan, np.abs(yt))
    rel = np.abs((yt - yp) / denom)
    median_rel = float(np.nanmedian(rel)) if np.any(np.isfinite(rel)) else float("nan")
    return {
        "mae": float(mean_absolute_error(yt, yp)),
        "rmse": rmse,
        "r2": float(r2_score(yt, yp)),
        "median_relative_error": median_rel,
    }


def _require_matplotlib() -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise DependencyMissingError(
            "matplotlib est requis pour les graphiques ML. Installez-le avec : uv add matplotlib"
        ) from exc
    return plt


def plot_roc(y_true: Any, y_proba: Any, *, positive_label: Any = 1) -> Any:
    """Trace une courbe ROC (binaire)."""
    from sklearn.metrics import auc, roc_curve

    yt = (np.asarray(y_true) == positive_label).astype(int)
    proba = np.asarray(y_proba)
    if proba.ndim == 2:
        proba = proba[:, 1]
    fpr, tpr, _ = roc_curve(yt, proba)
    roc_auc = auc(fpr, tpr)

    plt = _require_matplotlib()
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"ROC (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("Taux de faux positifs")
    ax.set_ylabel("Taux de vrais positifs")
    ax.set_title("Courbe ROC")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def plot_pr(y_true: Any, y_proba: Any, *, positive_label: Any = 1) -> Any:
    """Trace une courbe précision-rappel (binaire)."""
    from sklearn.metrics import average_precision_score, precision_recall_curve

    yt = (np.asarray(y_true) == positive_label).astype(int)
    proba = np.asarray(y_proba)
    if proba.ndim == 2:
        proba = proba[:, 1]
    precision, recall, _ = precision_recall_curve(yt, proba)
    ap = average_precision_score(yt, proba)

    plt = _require_matplotlib()
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, label=f"PR (AUC-PR = {ap:.3f})")
    ax.set_xlabel("Rappel")
    ax.set_ylabel("Précision")
    ax.set_title("Courbe précision-rappel")
    ax.legend(loc="lower left")
    fig.tight_layout()
    return fig


def plot_calibration(y_true: Any, y_proba: Any, *, positive_label: Any = 1, n_bins: int = 10) -> Any:
    """Trace une courbe de calibration (binaire)."""
    from sklearn.calibration import calibration_curve

    yt = (np.asarray(y_true) == positive_label).astype(int)
    proba = np.asarray(y_proba)
    if proba.ndim == 2:
        proba = proba[:, 1]
    prob_true, prob_pred = calibration_curve(yt, proba, n_bins=n_bins, strategy="uniform")

    plt = _require_matplotlib()
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(prob_pred, prob_true, marker="o", label="Modèle")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Parfaitement calibré")
    ax.set_xlabel("Probabilité prédite moyenne")
    ax.set_ylabel("Fraction de positifs")
    ax.set_title("Courbe de calibration")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def plot_confusion_matrix(y_true: Any, y_pred: Any, *, labels: list[Any] | None = None) -> Any:
    """Trace une matrice de confusion."""
    from sklearn.metrics import confusion_matrix

    yt = _as_1d_array(y_true, "y_true")
    yp = _as_1d_array(y_pred, "y_pred")
    cm = confusion_matrix(yt, yp, labels=labels)
    display_labels = labels if labels is not None else list(np.unique(np.concatenate([yt, yp])))

    plt = _require_matplotlib()
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set_xticks(range(len(display_labels)))
    ax.set_yticks(range(len(display_labels)))
    ax.set_xticklabels([str(x) for x in display_labels], rotation=45, ha="right")
    ax.set_yticklabels([str(x) for x in display_labels])
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Observé")
    ax.set_title("Matrice de confusion")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    fig.tight_layout()
    return fig
