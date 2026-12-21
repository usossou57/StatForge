"""Diagnostics ML (Phase 25 T25.8).

Fuite de données, surapprentissage et signaux de risque pour modèles prédictifs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.diagnostics.models import DiagnosticFinding, Severity
from app.errors import InvalidMethodInputError

OVERFITTING_GAP_THRESHOLD = 0.15
LEAKAGE_CORRELATION_THRESHOLD = 0.98


def check_leakage(
    df: pd.DataFrame,
    target: str,
    predictors: list[str] | None = None,
    *,
    post_event_columns: list[str] | None = None,
    id_like_columns: list[str] | None = None,
) -> list[DiagnosticFinding]:
    """Détecte des signaux simples de fuite de données.

    Signaux :
    - prédicteur quasi parfaitement corrélé à la cible (|corr| >= 0.98)
    - prédicteur identifiant (valeurs uniques quasi totales)
    - prédicteur signalé comme post-événement
    """
    if not isinstance(df, pd.DataFrame):
        raise InvalidMethodInputError("Le paramètre 'df' doit être un pandas DataFrame.")
    if target not in df.columns:
        raise InvalidMethodInputError(f"Colonne target '{target}' absente des données.")

    cols = predictors if predictors is not None else [c for c in df.columns if c != target]
    if not isinstance(cols, list):
        raise InvalidMethodInputError("predictors doit être une liste.")
    for col in cols:
        if col not in df.columns:
            raise InvalidMethodInputError(f"Colonne predictor '{col}' absente des données.")

    findings: list[DiagnosticFinding] = []
    post_event = set(post_event_columns or [])
    id_like = set(id_like_columns or [])
    n = len(df)
    y = df[target]

    for col in cols:
        if col == target:
            continue
        x = df[col]

        # explicit post-event
        if col in post_event:
            findings.append(DiagnosticFinding(
                code="LEAKAGE_SUSPECTED",
                severity=Severity.WARNING,
                message=f"La variable '{col}' est signalée comme post-événement ; risque de fuite de données.",
                details={"column": col, "reason": "post_event"},
            ))

        # id-like
        nunique = x.nunique(dropna=True)
        is_integer_like = pd.api.types.is_integer_dtype(x) or pd.api.types.is_object_dtype(x) or pd.api.types.is_string_dtype(x) or isinstance(x.dtype, pd.CategoricalDtype)
        if col in id_like or (n >= 20 and nunique == n and is_integer_like):
            findings.append(DiagnosticFinding(
                code="LEAKAGE_SUSPECTED",
                severity=Severity.WARNING,
                message=f"La variable '{col}' ressemble à un identifiant ; risque de fuite/mémorisation.",
                details={"column": col, "reason": "identifier", "n_unique": int(nunique), "n_rows": int(n)},
            ))
            continue

        # near-perfect correlation (numeric only)
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            pair = pd.concat([x, y], axis=1).dropna()
            if len(pair) >= 5:
                corr = float(pair.iloc[:, 0].corr(pair.iloc[:, 1]))
                if np.isfinite(corr) and abs(corr) >= LEAKAGE_CORRELATION_THRESHOLD:
                    findings.append(DiagnosticFinding(
                        code="LEAKAGE_SUSPECTED",
                        severity=Severity.WARNING,
                        message=(
                            f"La variable '{col}' est quasi parfaitement corrélée à la cible "
                            f"(|corr|={abs(corr):.3f} >= {LEAKAGE_CORRELATION_THRESHOLD})."
                        ),
                        details={"column": col, "reason": "high_correlation", "correlation": corr, "threshold": LEAKAGE_CORRELATION_THRESHOLD},
                    ))
        else:
            # categorical/target association: if mapping is one-to-one per value
            pair = pd.concat([x.astype("object"), y.astype("object")], axis=1).dropna()
            if len(pair) >= 20:
                # check if each predictor value maps to a single target value and covers target well
                nunique_x = pair.iloc[:, 0].nunique()
                nunique_y = pair.iloc[:, 1].nunique()
                if nunique_x > 1 and nunique_x == len(pair):
                    # already handled as identifier-like
                    pass
                elif nunique_x > 1:
                    max_group_purity = pair.groupby(pair.columns[0])[pair.columns[1]].apply(lambda s: s.value_counts(normalize=True).max()).mean()
                    if float(max_group_purity) >= 0.99 and nunique_x >= nunique_y:
                        findings.append(DiagnosticFinding(
                            code="LEAKAGE_SUSPECTED",
                            severity=Severity.WARNING,
                            message=f"La variable '{col}' prédit presque parfaitement la cible (pureté moyenne {max_group_purity:.3f}).",
                            details={"column": col, "reason": "categorical_purity", "mean_purity": float(max_group_purity)},
                        ))

    # dedupe by (code, column, reason)
    seen = set()
    unique: list[DiagnosticFinding] = []
    for f in findings:
        key = (f.code, f.details.get("column"), f.details.get("reason"))
        if key in seen:
            continue
        seen.add(key)
        unique.append(f)
    return unique


def check_overfitting(
    train_score: float,
    validation_score: float,
    *,
    metric_name: str = "score",
    threshold: float = OVERFITTING_GAP_THRESHOLD,
) -> list[DiagnosticFinding]:
    """Signale un surapprentissage si l'écart train-validation est élevé.

    Args:
        train_score: Score sur apprentissage.
        validation_score: Score sur validation/CV.
        metric_name: Nom de la métrique.
        threshold: Seuil d'écart (défaut 0.15 = 15 points).

    Returns:
        Liste de diagnostics.
    """
    for name, val in [("train_score", train_score), ("validation_score", validation_score), ("threshold", threshold)]:
        if not isinstance(val, (int, float)) or not np.isfinite(float(val)):
            raise InvalidMethodInputError(f"Le paramètre '{name}' doit être numérique fini.")
    if threshold < 0:
        raise InvalidMethodInputError("threshold doit être >= 0.")

    gap = float(train_score) - float(validation_score)
    if gap > float(threshold):
        return [DiagnosticFinding(
            code="OVERFITTING_SUSPECTED",
            severity=Severity.WARNING,
            message=(
                f"Écart train/validation important sur {metric_name} ({gap:.3f} > {float(threshold):.3f}). "
                "Risque de surapprentissage."
            ),
            details={"metric": metric_name, "train_score": float(train_score), "validation_score": float(validation_score), "gap": gap, "threshold": float(threshold)},
        )]
    return []
