"""Diagnostics spécifiques aux séries temporelles (Phase 22)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from app.diagnostics.models import DiagnosticFinding, Severity
from app.errors import InvalidMethodInputError

# Seuil de significativité conventionnel des diagnostics de séries
# temporelles (convention usuelle des tests de racine unitaire et
# d'autocorrélation des résidus, alpha = 0,05).
TIME_SERIES_ALPHA = 0.05


def _convergence_status(fit_result: Any) -> tuple[bool | None, Any]:
    """Extrait l'indicateur de convergence d'un résultat ajusté."""
    mle_retvals = getattr(fit_result, "mle_retvals", None)
    converged: bool | None = None
    status: Any = None

    if isinstance(mle_retvals, dict):
        converged = mle_retvals.get("converged", mle_retvals.get("success"))
        status = mle_retvals.get("status")
    elif mle_retvals is not None:
        converged = getattr(
            mle_retvals, "success", getattr(mle_retvals, "converged", None)
        )
        status = getattr(mle_retvals, "status", None)
    return converged, status


def check_exponential_smoothing_convergence(
    fit_result: Any,
    optimization_warnings: Sequence[str] | None = None,
) -> list[DiagnosticFinding]:
    """Vérifie la convergence de l'optimisation du lissage exponentiel.

    Args:
        fit_result: Résultat ajusté de ``ExponentialSmoothing``.
        optimization_warnings: Messages d'avertissement de convergence
            éventuellement capturés pendant l'ajustement.

    Returns:
        Liste de ``DiagnosticFinding`` (code ``NONCONVERGENCE``).
    """
    findings: list[DiagnosticFinding] = []
    warning_messages = [str(message) for message in (optimization_warnings or [])]
    converged, status = _convergence_status(fit_result)

    if converged is False:
        findings.append(
            DiagnosticFinding(
                code="NONCONVERGENCE",
                severity=Severity.CERTAIN_ISSUE,
                message=(
                    "L'optimisation des paramètres de lissage exponentiel n'a "
                    "pas convergé. Les estimations sont peu fiables ; envisagez "
                    "de simplifier le modèle ou de vérifier la série."
                ),
                details={
                    "converged": False,
                    "status": str(status) if status is not None else None,
                    "warnings": warning_messages,
                },
            )
        )
    elif warning_messages:
        findings.append(
            DiagnosticFinding(
                code="NONCONVERGENCE",
                severity=Severity.PROBABLE_ISSUE,
                message=(
                    "Des avertissements de convergence ont été émis lors de "
                    "l'ajustement du lissage exponentiel. Interprétez les "
                    "paramètres avec prudence."
                ),
                details={
                    "converged": converged,
                    "warnings": warning_messages,
                },
            )
        )

    return findings


def check_stationarity(
    p_value: float,
    test: str,
    null_hypothesis: str,
    alpha: float = 0.05,
    variable: str | None = None,
    extra_details: dict[str, Any] | None = None,
) -> list[DiagnosticFinding]:
    """Signale une série probablement non stationnaire (``NON_STATIONARY_SERIES``).

    Le raisonnement dépend de l'hypothèse nulle du test :

    * ``"unit_root"`` (ADF) : H0 = racine unitaire. On conclut à la
      non-stationnarité lorsque H0 n'est pas rejetée (``p >= alpha``).
    * ``"stationarity"`` (KPSS) : H0 = stationnarité. On conclut à la
      non-stationnarité lorsque H0 est rejetée (``p < alpha``).

    Args:
        p_value: p-value du test de stationnarité.
        test: Nom du test (``"adf"`` ou ``"kpss"``).
        null_hypothesis: ``"unit_root"`` ou ``"stationarity"``.
        alpha: Seuil de significativité (0,05 par défaut, source : convention
            usuelle des tests de racine unitaire).
        variable: Nom de la variable testée, si disponible.
        extra_details: Détails supplémentaires à joindre au diagnostic.

    Returns:
        Liste de ``DiagnosticFinding`` (vide si la série est jugée
        stationnaire ou si la p-value n'est pas finie).

    Raises:
        InvalidMethodInputError: Si ``null_hypothesis`` est inconnu ou si
            ``alpha`` est hors de ``]0, 1[``.
    """
    if null_hypothesis not in {"unit_root", "stationarity"}:
        raise InvalidMethodInputError(
            "Le paramètre 'null_hypothesis' doit valoir 'unit_root' ou "
            f"'stationarity' (reçu : {null_hypothesis!r})."
        )
    if not (0.0 < float(alpha) < 1.0):
        raise InvalidMethodInputError(
            f"Le seuil 'alpha' doit être strictement compris entre 0 et 1 "
            f"(reçu : {alpha!r})."
        )
    try:
        p_float = float(p_value)
    except (TypeError, ValueError):
        return []
    if not math.isfinite(p_float):
        return []

    rejected = p_float < alpha
    non_stationary = rejected if null_hypothesis == "stationarity" else not rejected
    if not non_stationary:
        return []

    label = f"'{variable}'" if variable else "étudiée"
    if null_hypothesis == "unit_root":
        message = (
            f"Le test {test.upper()} ne rejette pas l'hypothèse de racine "
            f"unitaire (p = {p_float:.4f} >= {alpha:.2f}) : la série {label} "
            "est probablement non stationnaire. Envisagez une différenciation "
            "ou un modèle incluant une tendance."
        )
    else:
        message = (
            f"Le test {test.upper()} rejette l'hypothèse de stationnarité "
            f"(p = {p_float:.4f} < {alpha:.2f}) : la série {label} est "
            "probablement non stationnaire. Envisagez une différenciation ou "
            "un modèle incluant une tendance."
        )

    details: dict[str, Any] = {
        "test": test,
        "p_value": p_float,
        "alpha": float(alpha),
        "null_hypothesis": null_hypothesis,
        "variable": variable,
    }
    if extra_details:
        details.update(extra_details)

    return [
        DiagnosticFinding(
            code="NON_STATIONARY_SERIES",
            severity=Severity.PROBABLE_ISSUE,
            message=message,
            details=details,
        )
    ]


def check_cointegration(
    method: str,
    p_value: float | None = None,
    rank: int | None = None,
    n_variables: int | None = None,
    variables: Sequence[str] | None = None,
    alpha: float = 0.05,
) -> list[DiagnosticFinding]:
    """Signale l'absence de cointégration (``NON_STATIONARY_SERIES``).

    * Engle-Granger : H0 = absence de cointégration ; elle est rejetée si
      ``p_value < alpha``.
    * Johansen : le rang de cointégration est comparé à 0 au seuil ``alpha``
      (tests de trace et de valeur propre maximale) ; absence de
      cointégration si ``rank == 0``.

    Args:
        method: ``"engle_granger"`` ou ``"johansen"``.
        p_value: p-value du test d'Engle-Granger (méthode EG).
        rank: Rang de cointégration estimé (méthode Johansen).
        n_variables: Nombre de variables impliquées.
        variables: Noms des variables impliquées.
        alpha: Seuil de significativité.

    Returns:
        Liste de ``DiagnosticFinding`` (vide si une cointégration est
        détectée).

    Raises:
        InvalidMethodInputError: Si la méthode est inconnue ou si les
            paramètres requis sont absents.
    """
    if method not in {"engle_granger", "johansen"}:
        raise InvalidMethodInputError(
            "Le paramètre 'method' doit valoir 'engle_granger' ou 'johansen' "
            f"(reçu : {method!r})."
        )
    details: dict[str, Any] = {
        "method": method,
        "alpha": float(alpha),
        "n_variables": n_variables,
        "variables": list(variables) if variables else None,
    }

    if method == "engle_granger":
        if p_value is None:
            raise InvalidMethodInputError(
                "Une p-value est requise pour le test d'Engle-Granger."
            )
        p_float = float(p_value)
        details["p_value"] = p_float
        if not math.isfinite(p_float):
            return []
        if p_float < alpha:
            return []
        message = (
            "Le test d'Engle-Granger ne rejette pas l'absence de cointégration "
            f"(p = {p_float:.4f} >= {alpha:.2f}) : les séries sont probablement "
            "non stationnaires et non cointégrées. Une régression en niveaux "
            "peut produire des résultats fallacieux (régression fallacieuse)."
        )
    else:
        if rank is None:
            raise InvalidMethodInputError(
                "Un rang de cointégration est requis pour le test de Johansen."
            )
        rank_int = int(rank)
        details["rank"] = rank_int
        if rank_int > 0:
            return []
        message = (
            "Le test de Johansen indique un rang de cointégration nul au seuil "
            f"{alpha:.2f} : les séries sont probablement non stationnaires et "
            "non cointégrées. Une régression en niveaux peut produire des "
            "résultats fallacieux (régression fallacieuse)."
        )

    return [
        DiagnosticFinding(
            code="NON_STATIONARY_SERIES",
            severity=Severity.PROBABLE_ISSUE,
            message=message,
            details=details,
        )
    ]


def check_arima_convergence(
    fit_result: Any,
    optimization_warnings: Sequence[str] | None = None,
) -> list[DiagnosticFinding]:
    """Vérifie la convergence de l'optimisation d'un modèle ARIMA.

    Args:
        fit_result: Résultat ajusté de ``statsmodels.tsa.arima.model.ARIMA``.
        optimization_warnings: Messages d'avertissement de convergence
            capturés pendant l'ajustement.

    Returns:
        Liste de ``DiagnosticFinding`` (code ``NONCONVERGENCE``).
    """
    findings: list[DiagnosticFinding] = []
    warning_messages = [str(message) for message in (optimization_warnings or [])]
    converged, status = _convergence_status(fit_result)

    if converged is False:
        findings.append(
            DiagnosticFinding(
                code="NONCONVERGENCE",
                severity=Severity.CERTAIN_ISSUE,
                message=(
                    "L'optimisation des paramètres du modèle ARIMA n'a pas "
                    "convergé. Les estimations sont peu fiables ; envisagez "
                    "de simplifier l'ordre du modèle ou de vérifier la série."
                ),
                details={
                    "model": "arima",
                    "converged": False,
                    "status": str(status) if status is not None else None,
                    "warnings": warning_messages,
                },
            )
        )
    elif warning_messages:
        findings.append(
            DiagnosticFinding(
                code="NONCONVERGENCE",
                severity=Severity.PROBABLE_ISSUE,
                message=(
                    "Des avertissements de convergence ont été émis lors de "
                    "l'ajustement du modèle ARIMA. Interprétez les paramètres "
                    "avec prudence."
                ),
                details={
                    "model": "arima",
                    "converged": converged,
                    "warnings": warning_messages,
                },
            )
        )
    return findings


def check_residual_autocorrelation(
    statistic: float,
    p_value: float,
    lags: int,
    model_df: int,
    alpha: float = TIME_SERIES_ALPHA,
    variable: str | None = None,
) -> list[DiagnosticFinding]:
    """Signale des résidus autocorrélés par le test de Ljung-Box.

    H0 du test de Ljung-Box : les résidus ne sont pas autocorrélés. On
    conclut à l'autocorrélation des résidus lorsque ``p < alpha``.

    Args:
        statistic: Statistique Q du test de Ljung-Box.
        p_value: p-value du test de Ljung-Box.
        lags: Nombre de décalages testés.
        model_df: Degrés de liberté ajustés (nombre de paramètres AR/MA).
        alpha: Seuil de significativité (0,05 par défaut).
        variable: Nom de la série modélisée, si disponible.

    Returns:
        Liste de ``DiagnosticFinding`` (code ``AUTOCORRELATED_RESIDUALS``),
        vide si les résidus ne sont pas autocorrélés ou si la p-value n'est
        pas finie.

    Raises:
        InvalidMethodInputError: Si ``alpha`` est hors de ``]0, 1[``, si
            ``lags`` < 1 ou si ``model_df`` est négatif.
    """
    if not (0.0 < float(alpha) < 1.0):
        raise InvalidMethodInputError(
            f"Le seuil 'alpha' doit être strictement compris entre 0 et 1 "
            f"(reçu : {alpha!r})."
        )
    if isinstance(lags, bool) or not isinstance(lags, (int, np.integer)):
        raise InvalidMethodInputError(
            "Le paramètre 'lags' doit être un entier supérieur ou égal à 1."
        )
    if int(lags) < 1:
        raise InvalidMethodInputError(
            f"Le paramètre 'lags' doit être supérieur ou égal à 1 "
            f"(reçu : {lags!r})."
        )
    if isinstance(model_df, bool) or not isinstance(
        model_df, (int, np.integer)
    ):
        raise InvalidMethodInputError(
            "Le paramètre 'model_df' doit être un entier supérieur ou égal à 0."
        )
    if int(model_df) < 0:
        raise InvalidMethodInputError(
            f"Le paramètre 'model_df' doit être supérieur ou égal à 0 "
            f"(reçu : {model_df!r})."
        )
    try:
        p_float = float(p_value)
        stat_float = float(statistic)
    except (TypeError, ValueError):
        return []
    if not (math.isfinite(p_float) and math.isfinite(stat_float)):
        return []
    if p_float >= alpha:
        return []

    label = f" de la série '{variable}'" if variable else ""
    return [
        DiagnosticFinding(
            code="AUTOCORRELATED_RESIDUALS",
            severity=Severity.PROBABLE_ISSUE,
            message=(
                "Le test de Ljung-Box rejette l'absence d'autocorrélation des "
                f"résidus{label} (Q = {stat_float:.4f}, "
                f"{int(lags)} décalages, p = {p_float:.4f} < {alpha:.2f}). "
                "Les résidus sont probablement autocorrélés : le modèle "
                "pourrait être mal spécifié ou insuffisamment différencié."
            ),
            details={
                "test": "ljung_box",
                "statistic": stat_float,
                "p_value": p_float,
                "lags": int(lags),
                "model_df": int(model_df),
                "alpha": float(alpha),
                "variable": variable,
            },
        )
    ]


def check_var_stability(
    is_stable: bool,
    roots_modulus: Sequence[float],
    variables: Sequence[str] | None = None,
) -> list[DiagnosticFinding]:
    """Signale un modèle VAR instable (``NON_STATIONARY_SERIES``).

    Un VAR est stable lorsque toutes les racines caractéristiques de sa
    matrice compagnon sont strictement à l'intérieur du cercle unité
    (module < 1). Une racine de module >= 1 rend les réponses
    impulsionnelles explosives et invalide l'inférence usuelle.

    Args:
        is_stable: Indicateur de stabilité calculé par statsmodels
            (``VARResults.is_stable()``).
        roots_modulus: Modules des racines de la matrice compagnon.
        variables: Noms des variables endogènes du modèle.

    Returns:
        Liste de ``DiagnosticFinding`` (vide si le VAR est stable).
    """
    if bool(is_stable):
        return []

    moduli: list[float] = []
    for value in roots_modulus:
        try:
            modulus = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(modulus):
            moduli.append(modulus)

    detail_variables = list(variables) if variables else None
    return [
        DiagnosticFinding(
            code="NON_STATIONARY_SERIES",
            severity=Severity.PROBABLE_ISSUE,
            message=(
                "Le modèle VAR estimé est instable : au moins une racine "
                "caractéristique de la matrice compagnon a un module "
                "supérieur ou égal à 1. Les réponses impulsionnelles "
                "divergent et l'inférence standard n'est pas valide ; "
                "envisagez de différencier les séries ou de revoir l'ordre "
                "du modèle."
            ),
            details={
                "model": "var",
                "stable": False,
                "roots_modulus": moduli,
                "variables": detail_variables,
            },
        )
    ]


def check_vecm_stability(
    n_unit_roots: int,
    expected_unit_roots: int,
    n_explosive_roots: int,
    roots_modulus: Sequence[float] | None = None,
    tolerance: float = 1e-5,
) -> list[DiagnosticFinding]:
    """Signale un VECM dont la stabilité est incompatible avec le rang.

    Pour un VECM à ``k`` variables et de rang de cointégration ``r``, la
    matrice compagnon doit présenter exactement ``k - r`` racines unitaires
    et aucune racine de module strictement supérieur à 1 en dehors de la
    tolérance numérique. Un nombre de racines unitaires différent ou une
    racine explosive signale un rang mal spécifié ou des séries qui ne
    vérifient pas les hypothèses du VECM.

    Args:
        n_unit_roots: Nombre de racines de module égal à 1 (à ``tolerance``
            près).
        expected_unit_roots: Nombre attendu de racines unitaires
            (``k - r``).
        n_explosive_roots: Nombre de racines de module > 1 + ``tolerance``.
        roots_modulus: Modules des racines de la matrice compagnon.
        tolerance: Tolérance numérique sur le module des racines unitaires.

    Returns:
        Liste de ``DiagnosticFinding`` (vide si la stabilité est conforme).
    """
    for name, value in (
        ("n_unit_roots", n_unit_roots),
        ("expected_unit_roots", expected_unit_roots),
        ("n_explosive_roots", n_explosive_roots),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise InvalidMethodInputError(
                f"Le paramètre '{name}' doit être un entier supérieur ou "
                "égal à 0."
            )
        if int(value) < 0:
            raise InvalidMethodInputError(
                f"Le paramètre '{name}' doit être supérieur ou égal à 0 "
                f"(reçu : {value})."
            )
    if not math.isfinite(float(tolerance)) or float(tolerance) <= 0:
        raise InvalidMethodInputError(
            "Le paramètre 'tolerance' doit être strictement positif."
        )
    if int(expected_unit_roots) < 1:
        raise InvalidMethodInputError(
            "Le paramètre 'expected_unit_roots' doit être supérieur ou égal "
            "à 1 pour un VECM."
        )

    n_unit = int(n_unit_roots)
    expected = int(expected_unit_roots)
    n_explosive = int(n_explosive_roots)
    if n_unit == expected and n_explosive == 0:
        return []

    moduli: list[float] = []
    for root_modulus in roots_modulus or []:
        try:
            modulus = float(root_modulus)
        except (TypeError, ValueError):
            continue
        if math.isfinite(modulus):
            moduli.append(modulus)

    if n_explosive > 0:
        reason = (
            f"{n_explosive} racine(s) explosive(s) de module strictement "
            "supérieur à 1 ont été détectées"
        )
    else:
        reason = (
            f"{n_unit} racine(s) unitaire(s) détectée(s) contre {expected} "
            "attendue(s) pour le rang de cointégration fourni"
        )
    return [
        DiagnosticFinding(
            code="NON_STATIONARY_SERIES",
            severity=Severity.PROBABLE_ISSUE,
            message=(
                "La stabilité du VECM estimé est incompatible avec le rang "
                f"de cointégration spécifié : {reason}. Le rang de "
                "cointégration est peut-être mal spécifié ou les séries ne "
                "sont pas intégrées d'ordre 1 ; vérifiez le rang via un test "
                "de Johansen et l'ordre d'intégration des séries."
            ),
            details={
                "model": "vecm",
                "stable": False,
                "n_unit_roots": n_unit,
                "expected_unit_roots": expected,
                "n_explosive_roots": n_explosive,
                "tolerance": float(tolerance),
                "roots_modulus": moduli,
            },
        )
    ]
