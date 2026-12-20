"""Diagnostics spécifiques aux séries temporelles (Phase 22)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from app.diagnostics.models import DiagnosticFinding, Severity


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
