"""Diagnostics spécifiques aux modèles de survie (Phase 21)."""
from __future__ import annotations

from typing import Any

import pandas as pd

from app.diagnostics.models import DiagnosticFinding, Severity


def check_proportional_hazards(ph_results: Any) -> list[DiagnosticFinding]:
    """
    Vérifie l'hypothèse des risques proportionnels via les résidus de Schoenfeld.

    Args:
        ph_results: Résultat de lifelines.statistics.proportional_hazard_test 
                    (objet StatisticalResult avec attribut .summary DataFrame).

    Returns:
        Liste de DiagnosticFinding (code: PROPORTIONAL_HAZARDS_VIOLATED).
    """
    findings: list[DiagnosticFinding] = []

    summary_df = getattr(ph_results, "summary", ph_results)
    if not isinstance(summary_df, pd.DataFrame) or summary_df.empty:
        return findings

    for index, row in summary_df.iterrows():
        p_value = row.get("p", row.get("p_value", None))
        if p_value is None or pd.isna(p_value):
            continue
        p_float = float(p_value)
        if p_float < 0.05:
            if "covariate" in row and not pd.isna(row["covariate"]):
                var_name = str(row["covariate"])
            elif isinstance(index, tuple):
                var_name = str(index[-1])
            else:
                var_name = str(index)
            findings.append(
                DiagnosticFinding(
                    code="PROPORTIONAL_HAZARDS_VIOLATED",
                    severity=Severity.PROBABLE_ISSUE,
                    message=(
                        f"Hypothèse des risques proportionnels violée pour '{var_name}' "
                        f"(p = {p_float:.4f}). L'effet de cette variable varie dans le temps. "
                        "Envisagez : stratification, interaction temps-variable, ou modèle AFT."
                    ),
                    details={
                        "variable": var_name,
                        "test": "schoenfeld_residuals",
                        "p_value": p_float,
                    },
                )
            )

    return findings


def check_survival_censoring(
    df: pd.DataFrame,
    duration: str,
    event: str,
    group: str | None = None,
) -> list[DiagnosticFinding]:
    """
    Vérifie les taux de censure et balance des groupes.

    Args:
        df: DataFrame.
        duration: Variable de temps.
        event: Variable événement.
        group: Variable de groupe optionnelle.

    Returns:
        Liste de DiagnosticFinding.
    """
    findings: list[DiagnosticFinding] = []

    n_total = len(df)
    n_events = df[event].sum()
    n_censored = n_total - n_events
    censoring_rate = n_censored / n_total

    if censoring_rate > 0.8:
        findings.append(
            DiagnosticFinding(
                code="HIGH_CENSORING_RATE",
                severity=Severity.WARNING,
                message=(
                    f"Taux de censure élevé ({censoring_rate:.1%}) : "
                    "les estimations de survie peuvent être imprécises. "
                    "Interprétez avec prudence les queues de la courbe."
                ),
                details={"censoring_rate": float(censoring_rate), "n_events": int(n_events)},
            )
        )
    elif censoring_rate > 0.5:
        findings.append(
            DiagnosticFinding(
                code="HIGH_CENSORING_RATE",
                severity=Severity.INFORMATION,
                message=f"Taux de censure modéré ({censoring_rate:.1%}).",
                details={"censoring_rate": float(censoring_rate)},
            )
        )

    # Balance des groupes si fourni
    if group is not None:
        group_counts = df.groupby(group)[event].agg(["count", "sum"])
        group_counts.columns = ["n", "events"]
        group_counts["censoring_rate"] = 1 - group_counts["events"] / group_counts["n"]

        high_censor_groups = group_counts[group_counts["censoring_rate"] > 0.8]
        if len(high_censor_groups) > 0:
            findings.append(
                DiagnosticFinding(
                    code="HIGH_CENSORING_RATE",
                    severity=Severity.WARNING,
                    message=(
                        f"{len(high_censor_groups)} groupe(x) avec censure > 80% : "
                        f"{', '.join(high_censor_groups.index.astype(str))}. "
                        "Comparaison entre groupes peu fiable."
                    ),
                    details={
                        "high_censoring_groups": high_censor_groups.index.tolist(),
                        "rates": high_censor_groups["censoring_rate"].to_dict(),
                    },
                )
            )

        # Taille minimale par groupe
        small_groups = group_counts[group_counts["n"] < 10]
        if len(small_groups) > 0:
            findings.append(
                DiagnosticFinding(
                    code="SMALL_GROUP_SIZE",
                    severity=Severity.WARNING,
                    message=(
                        f"{len(small_groups)} groupe(x) avec n < 10 : "
                        f"{', '.join(small_groups.index.astype(str))}. "
                        "Test de log-rank peu puissant."
                    ),
                    details={"small_groups": small_groups.index.tolist()},
                )
            )

    return findings


def run_all_survival_diagnostics(
    df: pd.DataFrame,
    duration: str,
    event: str,
    group: str | None = None,
    ph_results: Any | None = None,
) -> list[DiagnosticFinding]:
    """
    Exécute tous les diagnostics de survie pertinents.

    Args:
        df: DataFrame.
        duration: Variable temps.
        event: Variable événement.
        group: Variable groupe (optionnel).
        ph_results: Résultats du test PH (optionnel).

    Returns:
        Liste combinée de DiagnosticFinding.
    """
    findings: list = []

    findings.extend(check_survival_censoring(df, duration, event, group))
    if ph_results is not None:
        findings.extend(check_proportional_hazards(ph_results))

    return findings