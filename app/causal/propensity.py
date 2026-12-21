"""Score de propension et équilibre des covariables (Phase 24 T24.2).

Fonctions :
- ``estimate_propensity_scores`` : logit (statsmodels) pour P(T=1|X).
- ``check_covariate_balance`` : différences standardisées (SMD) avant/après
  pondération ; diagnostic ``POOR_COVARIATE_BALANCE`` si |SMD| > 0,1.
- ``check_overlap`` : signale les scores proches de 0 ou 1.

Référence seuil SMD : Austin, P.C. (2009). Balance diagnostics for comparing the
distribution of baseline covariates between treatment groups in propensity-score
matched samples. Statistics in Medicine, 28(25), 3083-3107.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from app.diagnostics.models import DiagnosticFinding, Severity
from app.errors import InvalidMethodInputError

SMD_THRESHOLD = 0.1
SMD_REFERENCE = "Austin (2009), Statistics in Medicine, 28(25), 3083-3107"


def _ensure_columns(df: pd.DataFrame, columns: list[str], role: str) -> None:
    for col in columns:
        if not isinstance(col, str) or not col:
            raise InvalidMethodInputError(
                f"Les noms de colonnes ({role}) doivent être des chaînes non vides."
            )
        if col not in df.columns:
            raise InvalidMethodInputError(f"Colonne {role} '{col}' absente des données.")


def _validate_treatment(series: pd.Series, treatment: str) -> pd.Series:
    if series.isna().any():
        raise InvalidMethodInputError(
            f"La variable de traitement '{treatment}' contient des valeurs manquantes."
        )
    unique = set(pd.Series(series.unique()).dropna().tolist())
    # accept bool or 0/1
    if unique.issubset({0, 1}):
        return series.astype(int)
    if len(unique) != 2:
        raise InvalidMethodInputError(
            f"La variable de traitement '{treatment}' doit être binaire (2 modalités)."
        )
    # map the two values deterministically
    ordered = sorted(unique, key=lambda x: str(x))
    mapping = {ordered[0]: 0, ordered[1]: 1}
    return series.map(mapping).astype(int)


def _prepare_covariates(df: pd.DataFrame, covariates: list[str]) -> pd.DataFrame:
    if not isinstance(covariates, list) or not covariates:
        raise InvalidMethodInputError(
            "Le paramètre 'covariates' doit contenir au moins une colonne."
        )
    _ensure_columns(df, covariates, "covariate")
    X = df[covariates].copy()
    # Encode categoricals as dummies; numeric kept as is.
    cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    if cat_cols:
        X = pd.get_dummies(X, columns=cat_cols, drop_first=True, dtype=float)
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            X[col] = pd.to_numeric(X[col], errors="coerce")
    if X.isna().any().any():
        raise InvalidMethodInputError(
            "Les covariables contiennent des valeurs manquantes ou non numériques après encodage."
        )
    # constant column for intercept
    X = X.astype(float)
    return X


def estimate_propensity_scores(
    df: pd.DataFrame,
    treatment: str,
    covariates: list[str],
) -> pd.Series:
    """Estime les scores de propension P(T=1|X) via un logit (statsmodels).

    Args:
        df: Données.
        treatment: Colonne binaire de traitement.
        covariates: Covariables d'ajustement.

    Returns:
        Série des scores de propension alignée sur ``df.index``.

    Raises:
        InvalidMethodInputError: entrées invalides.
    """
    if not isinstance(df, pd.DataFrame):
        raise InvalidMethodInputError("Le paramètre 'df' doit être un pandas DataFrame.")
    _ensure_columns(df, [treatment], "treatment")
    if not isinstance(covariates, list) or not covariates:
        raise InvalidMethodInputError(
            "Le paramètre 'covariates' doit contenir au moins une colonne."
        )
    _ensure_columns(df, covariates, "covariate")

    clean = df[[treatment, *covariates]].copy()
    n_before = len(clean)
    clean = clean.dropna()
    if len(clean) < len(df):
        # be strict: don't silently drop rows out of alignment
        raise InvalidMethodInputError(
            f"Valeurs manquantes détectées ({n_before - len(clean)} lignes). "
            "Traitez les valeurs manquantes avant l'estimation du score de propension."
        )

    y = _validate_treatment(clean[treatment], treatment)
    if y.nunique() < 2:
        raise InvalidMethodInputError(
            f"La variable de traitement '{treatment}' doit contenir deux groupes."
        )

    X = _prepare_covariates(clean, covariates)
    X = X.copy()
    X.insert(0, "_intercept", 1.0)

    import statsmodels.api as sm

    try:
        model = sm.Logit(y.astype(float), X.astype(float))
        result = model.fit(disp=False, maxiter=200)
    except Exception as exc:
        raise InvalidMethodInputError(
            f"Échec de l'estimation du score de propension (logit) : {exc}"
        ) from exc

    probs = result.predict(X)
    probs = pd.Series(np.clip(probs.to_numpy(dtype=float), 1e-6, 1 - 1e-6), index=df.index, name="propensity_score")
    return probs


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    total = float(np.sum(weights))
    if total == 0:
        return float("nan")
    return float(np.sum(weights * values) / total)


def _weighted_var(values: np.ndarray, weights: np.ndarray) -> float:
    mean = _weighted_mean(values, weights)
    total = float(np.sum(weights))
    if total == 0:
        return float("nan")
    return float(np.sum(weights * (values - mean) ** 2) / total)


def check_covariate_balance(
    df: pd.DataFrame,
    treatment: str,
    covariates: list[str],
    weights: pd.Series | np.ndarray | None = None,
) -> dict[str, Any]:
    """Calcule les différences standardisées (SMD) des covariables.

    Args:
        df: Données.
        treatment: Colonne binaire de traitement.
        covariates: Covariables à comparer.
        weights: Poids optionnels (par ex. IPTW). Si fournis, les SMD sont
            pondérées.

    Returns:
        Dictionnaire avec ``table`` (DataFrame SMD), ``diagnostics`` et
        ``max_abs_smd``.
    """
    if not isinstance(df, pd.DataFrame):
        raise InvalidMethodInputError("Le paramètre 'df' doit être un pandas DataFrame.")
    _ensure_columns(df, [treatment], "treatment")
    if not isinstance(covariates, list) or not covariates:
        raise InvalidMethodInputError(
            "Le paramètre 'covariates' doit contenir au moins une colonne."
        )
    _ensure_columns(df, covariates, "covariate")

    work = df[[treatment, *covariates]].copy()
    if weights is not None:
        w_series = pd.Series(weights, index=df.index if len(weights) == len(df) else work.index, dtype=float)
        work["_weight"] = w_series
    else:
        work["_weight"] = 1.0

    if work[[treatment, *covariates, "_weight"]].isna().any().any():
        raise InvalidMethodInputError(
            "Valeurs manquantes détectées dans le traitement, les covariables ou les poids."
        )

    t = _validate_treatment(work[treatment], treatment)
    w_arr = work["_weight"].to_numpy(dtype=float)
    if np.any(w_arr < 0) or not np.all(np.isfinite(w_arr)):
        raise InvalidMethodInputError("Les poids doivent être finis et >= 0.")

    treated_mask = t.to_numpy() == 1
    control_mask = t.to_numpy() == 0

    rows: list[dict[str, Any]] = []
    X = _prepare_covariates(work, covariates)
    for col in X.columns:
        x = X[col].to_numpy(dtype=float)
        wt = w_arr[treated_mask]
        wc = w_arr[control_mask]
        xt = x[treated_mask]
        xc = x[control_mask]
        mean_t = _weighted_mean(xt, wt)
        mean_c = _weighted_mean(xc, wc)
        var_t = _weighted_var(xt, wt)
        var_c = _weighted_var(xc, wc)
        denom = math.sqrt((var_t + var_c) / 2.0)
        smd = float((mean_t - mean_c) / denom) if denom > 0 else 0.0
        rows.append(
            {
                "covariate": col,
                "mean_treated": mean_t,
                "mean_control": mean_c,
                "smd": smd,
                "abs_smd": abs(smd),
            }
        )

    table = pd.DataFrame(rows)
    max_abs_smd = float(table["abs_smd"].max()) if not table.empty else 0.0
    diagnostics: list[DiagnosticFinding] = []
    poor = table[table["abs_smd"] > SMD_THRESHOLD]
    if not poor.empty:
        diagnostics.append(
            DiagnosticFinding(
                code="POOR_COVARIATE_BALANCE",
                severity=Severity.WARNING,
                message=(
                    f"{len(poor)} covariable(s) ont un déséquilibre important "
                    f"(|SMD| > {SMD_THRESHOLD:.1f}). L'estimation causale peut être biaisée."
                ),
                details={
                    "threshold": SMD_THRESHOLD,
                    "max_abs_smd": max_abs_smd,
                    "imbalanced_covariates": poor["covariate"].tolist(),
                    "source": SMD_REFERENCE,
                },
            )
        )

    return {
        "table": table,
        "diagnostics": diagnostics,
        "max_abs_smd": max_abs_smd,
        "threshold": SMD_THRESHOLD,
        "source": SMD_REFERENCE,
    }


def check_overlap(
    propensity_scores: pd.Series | np.ndarray,
    treatment: pd.Series | np.ndarray | None = None,
    *,
    lower: float = 0.05,
    upper: float = 0.95,
) -> dict[str, Any]:
    """Vérifie le chevauchement des scores de propension.

    Args:
        propensity_scores: Scores estimés.
        treatment: Groupe de traitement optionnel (pour résumé par groupe).
        lower: Seuil bas de support commun.
        upper: Seuil haut de support commun.

    Returns:
        Dictionnaire avec drapeaux, compteurs et diagnostic éventuel.
    """
    scores = pd.Series(np.asarray(propensity_scores, dtype=float), name="propensity_score")
    if scores.isna().any() or not np.all(np.isfinite(scores.to_numpy(dtype=float))):
        raise InvalidMethodInputError("Les scores de propension doivent être finis et sans valeur manquante.")
    if not ((scores >= 0) & (scores <= 1)).all():
        raise InvalidMethodInputError("Les scores de propension doivent être compris entre 0 et 1.")
    if not (0 < lower < upper < 1):
        raise InvalidMethodInputError("Les seuils d'overlap doivent vérifier 0 < lower < upper < 1.")

    below = int((scores < lower).sum())
    above = int((scores > upper).sum())
    out_of_support = int(((scores < lower) | (scores > upper)).sum())
    diagnostics: list[DiagnosticFinding] = []
    if out_of_support > 0:
        diagnostics.append(
            DiagnosticFinding(
                code="POOR_OVERLAP",
                severity=Severity.WARNING,
                message=(
                    f"{out_of_support} observation(s) ont un score de propension hors "
                    f"support commun [{lower:.2f}, {upper:.2f}] (proches de 0 ou 1). "
                    "Les estimations ATE/ATT peuvent être instables."
                ),
                details={"lower": lower, "upper": upper, "n_below": below, "n_above": above, "n_outside": out_of_support},
            )
        )

    summary: dict[str, Any] = {
        "n": len(scores),
        "min": float(scores.min()),
        "max": float(scores.max()),
        "n_below_lower": below,
        "n_above_upper": above,
        "n_outside_support": out_of_support,
        "lower": lower,
        "upper": upper,
    }
    if treatment is not None:
        t = pd.Series(treatment)
        if len(t) != len(scores):
            raise InvalidMethodInputError("treatment et propensity_scores doivent avoir la même longueur.")
        # basic per-group summary
        by_group = {}
        for value in sorted(pd.Series(t.unique()).dropna().tolist(), key=lambda x: str(x)):
            mask = t == value
            grp = scores[mask.to_numpy()]
            by_group[str(value)] = {
                "n": len(grp),
                "min": float(grp.min()) if len(grp) else None,
                "max": float(grp.max()) if len(grp) else None,
            }
        summary["by_group"] = by_group

    return {"summary": summary, "diagnostics": diagnostics}
