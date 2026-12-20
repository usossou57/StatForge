"""Diagnostics spécifiques aux séries temporelles (Phase 22)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from app.diagnostics.models import DiagnosticFinding, Severity
from app.errors import InvalidMethodInputError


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
