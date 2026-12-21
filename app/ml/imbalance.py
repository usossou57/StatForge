"""Gestion du déséquilibre de classes (Phase 25 T25.6)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.diagnostics.models import DiagnosticFinding, Severity
from app.errors import DependencyMissingError, InvalidMethodInputError

CLASS_IMBALANCE_THRESHOLD = 0.10


def detect_class_imbalance(y: Any, threshold: float = CLASS_IMBALANCE_THRESHOLD) -> dict[str, Any]:
    """Détecte un déséquilibre de classes.

    Args:
        y: Cible catégorielle/binaire.
        threshold: Seuil de proportion minoritaire (défaut 0.10).

    Returns:
        Dictionnaire avec proportions, minorité et diagnostics.
    """
    if not isinstance(threshold, (int, float)) or not (0 < float(threshold) < 0.5):
        raise InvalidMethodInputError("Le paramètre 'threshold' doit être dans (0, 0.5).")
    series = pd.Series(y).dropna()
    if series.empty:
        raise InvalidMethodInputError("La cible ne doit pas être vide.")
    counts = series.value_counts()
    if len(counts) < 2:
        raise InvalidMethodInputError("La cible doit contenir au moins 2 classes pour détecter un déséquilibre.")
    proportions = (counts / counts.sum()).to_dict()
    minority_label = counts.idxmin()
    minority_prop = float(counts.min() / counts.sum())

    diagnostics: list[DiagnosticFinding] = []
    if minority_prop < float(threshold):
        diagnostics.append(
            DiagnosticFinding(
                code="CLASS_IMBALANCE",
                severity=Severity.WARNING,
                message=(
                    f"La classe minoritaire ({minority_label!r}) représente {minority_prop:.1%} "
                    f"des observations (< {float(threshold):.0%})."
                ),
                details={
                    "minority_class": str(minority_label),
                    "minority_proportion": minority_prop,
                    "threshold": float(threshold),
                    "class_counts": {str(k): int(v) for k, v in counts.to_dict().items()},
                },
            )
        )

    return {
        "is_imbalanced": minority_prop < float(threshold),
        "minority_class": minority_label,
        "minority_proportion": minority_prop,
        "class_counts": {str(k): int(v) for k, v in counts.to_dict().items()},
        "class_proportions": {str(k): float(v) for k, v in proportions.items()},
        "threshold": float(threshold),
        "diagnostics": diagnostics,
    }


def apply_resampling(
    X_train: Any,
    y_train: Any,
    method: str = "smote",
    random_state: int = 0,
) -> tuple[Any, Any]:
    """Rééchantillonne les données d'entraînement uniquement.

    IMPORTANT: à appliquer uniquement sur les plis/données d'entraînement,
    jamais sur le jeu de test.

    Args:
        X_train: Features d'entraînement.
        y_train: Cible d'entraînement.
        method: "smote" ou "undersample".
        random_state: Graine.

    Returns:
        (X_resampled, y_resampled)
    """
    if not isinstance(method, str):
        raise InvalidMethodInputError("Le paramètre 'method' doit être une chaîne.")
    method_norm = method.strip().lower()
    if not isinstance(random_state, int) or random_state < 0:
        raise InvalidMethodInputError("random_state doit être un entier >= 0.")

    y_series = pd.Series(y_train)
    if y_series.nunique() < 2:
        raise InvalidMethodInputError("Le rééchantillonnage nécessite au moins 2 classes.")

    try:
        if method_norm == "smote":
            from imblearn.over_sampling import SMOTE

            # SMOTE needs k_neighbors < minority count
            min_count = int(y_series.value_counts().min())
            k_neighbors = min(5, max(1, min_count - 1))
            if min_count < 2:
                raise InvalidMethodInputError("SMOTE nécessite au moins 2 observations dans la classe minoritaire.")
            sampler = SMOTE(random_state=random_state, k_neighbors=k_neighbors)
        elif method_norm in {"undersample", "random_undersample", "under"}:
            from imblearn.under_sampling import RandomUnderSampler

            sampler = RandomUnderSampler(random_state=random_state)
        else:
            raise InvalidMethodInputError("method doit être 'smote' ou 'undersample'.")
    except ImportError as exc:
        raise DependencyMissingError(
            "imbalanced-learn est requis pour le rééchantillonnage. "
            "Installez-le avec : uv add --optional ml imbalanced-learn"
        ) from exc

    X_res, y_res = sampler.fit_resample(X_train, y_train)
    return X_res, y_res


def tune_decision_threshold(
    y_true: Any,
    y_proba: Any,
    metric: str = "f1",
) -> dict[str, Any]:
    """Trouve un seuil de décision optimal sur données de validation.

    IMPORTANT: utiliser sur un jeu de validation, pas sur le jeu de test.

    Args:
        y_true: Labels réels (validation).
        y_proba: Probabilités de la classe positive.
        metric: Métrique à maximiser ("f1", "accuracy", "balanced_accuracy").

    Returns:
        Dictionnaire avec le meilleur seuil et son score.
    """
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

    yt = np.asarray(y_true).astype(int)
    prob = np.asarray(y_proba, dtype=float)
    if prob.ndim == 2:
        prob = prob[:, 1]
    if len(yt) != len(prob):
        raise InvalidMethodInputError("y_true et y_proba doivent avoir la même longueur.")
    if len(np.unique(yt)) < 2:
        raise InvalidMethodInputError("y_true doit contenir au moins 2 classes.")

    metric_norm = metric.strip().lower()
    scorers = {
        "f1": lambda t, p: f1_score(t, p, zero_division=0),
        "accuracy": lambda t, p: accuracy_score(t, p),
        "balanced_accuracy": lambda t, p: balanced_accuracy_score(t, p),
    }
    if metric_norm not in scorers:
        raise InvalidMethodInputError("metric doit être 'f1', 'accuracy' ou 'balanced_accuracy'.")
    scorer = scorers[metric_norm]

    thresholds = np.linspace(0.05, 0.95, 19)
    best_threshold = 0.5
    best_score = -1.0
    rows = []
    for thr in thresholds:
        pred = (prob >= thr).astype(int)
        score = float(scorer(yt, pred))
        rows.append({"threshold": float(thr), "score": score})
        if score > best_score:
            best_score = score
            best_threshold = float(thr)

    return {
        "best_threshold": best_threshold,
        "best_score": best_score,
        "metric": metric_norm,
        "thresholds": rows,
        "note": "Seuil sélectionné sur données de validation ; ne pas optimiser sur le jeu de test.",
    }
