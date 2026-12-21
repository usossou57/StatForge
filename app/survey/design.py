"""Plan de sondage (Phase 23 T23.1).

Définit ``SurveyDesign`` (spécification V2 §7.3) — déclaré par l'utilisateur,
jamais déduit par un LLM — et la validation déterministe des colonnes du plan.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from app.diagnostics.models import DiagnosticFinding, Severity
from app.errors import InvalidMethodInputError

# Codes de diagnostic déterministes produits par la validation du plan de
# sondage. Source : spécification V2, tâche T23.1.
NONPOSITIVE_WEIGHTS = "NONPOSITIVE_WEIGHTS"
MISSING_WEIGHTS = "MISSING_WEIGHTS"
SINGLE_PSU_STRATUM = "SINGLE_PSU_STRATUM"

# Nombre maximum d'exemples de lignes inclus dans les détails d'un diagnostic.
_MAX_DETAIL_EXAMPLES = 5


@dataclass(frozen=True)
class SurveyDesign:
    """Plan de sondage déclaré par l'utilisateur (jamais déduit par un LLM)."""

    weight: str | None = None  # colonne des poids
    strata: str | None = None
    cluster: str | None = None  # unité primaire d'échantillonnage (UPE)
    fpc: str | None = None  # correction de population finie
    nest: bool = False
    domain: str | None = None  # colonne définissant les sous-populations


def _validate_design_columns(df: pd.DataFrame, design: SurveyDesign) -> None:
    """Vérifie que les colonnes déclarées existent dans ``df``."""
    declared = {
        "weight": design.weight,
        "strata": design.strata,
        "cluster": design.cluster,
        "fpc": design.fpc,
        "domain": design.domain,
    }
    missing = [
        f"{role}='{column}'"
        for role, column in declared.items()
        if column is not None and column not in df.columns
    ]
    if missing:
        raise InvalidMethodInputError(
            "Colonnes du plan de sondage absentes des données : "
            + ", ".join(missing)
            + "."
        )


def validate_survey_design(
    df: pd.DataFrame,
    design: SurveyDesign,
) -> list[DiagnosticFinding]:
    """Valide un plan de sondage par rapport aux données.

    Contrôles déterministes (spécification V2, T23.1) :

    - poids manquants (``MISSING_WEIGHTS``) ;
    - poids nuls ou négatifs, donc invalides (``NONPOSITIVE_WEIGHTS``) ;
    - strates ne contenant qu'une seule unité primaire d'échantillonnage
      (UPE) (``SINGLE_PSU_STRATUM``). Sans colonne ``cluster``, chaque ligne
      est considérée comme une UPE distincte (comportement par défaut de
      ``survey::svydesign(ids = ~1)``).

    Args:
        df: DataFrame contenant les données de l'enquête.
        design: Plan de sondage déclaré par l'utilisateur.

    Returns:
        Liste de ``DiagnosticFinding`` (vide si le plan est valide).

    Raises:
        InvalidMethodInputError: Si ``df`` n'est pas un DataFrame, si
            ``design`` n'est pas un ``SurveyDesign``, si une colonne déclarée
            est absente ou si la colonne de poids n'est pas numérique.
    """
    if not isinstance(df, pd.DataFrame):
        raise InvalidMethodInputError(
            "Le paramètre 'df' doit être un pandas DataFrame."
        )
    if not isinstance(design, SurveyDesign):
        raise InvalidMethodInputError(
            "Le paramètre 'design' doit être une instance de SurveyDesign."
        )

    _validate_design_columns(df, design)
    findings: list[DiagnosticFinding] = []

    # ── Contrôles des poids ────────────────────────────────────────────
    if design.weight is not None:
        weights = df[design.weight]
        if not pd.api.types.is_numeric_dtype(weights):
            raise InvalidMethodInputError(
                f"La colonne de poids '{design.weight}' doit être numérique."
            )

        missing_mask = weights.isna()
        n_missing = int(missing_mask.sum())
        if n_missing > 0:
            findings.append(
                DiagnosticFinding(
                    code=MISSING_WEIGHTS,
                    severity=Severity.CERTAIN_ISSUE,
                    message=(
                        f"La colonne de poids '{design.weight}' contient "
                        f"{n_missing} valeur(s) manquante(s). Les observations "
                        "correspondantes ne peuvent pas être pondérées."
                    ),
                    details={
                        "column": design.weight,
                        "n_missing": n_missing,
                        "n_total": len(weights),
                    },
                )
            )

        nonpositive_mask = weights.notna() & (weights <= 0)
        n_nonpositive = int(nonpositive_mask.sum())
        if n_nonpositive > 0:
            nonpositive_positions = nonpositive_mask.to_numpy().nonzero()[0]
            examples = [
                int(pos) for pos in nonpositive_positions[:_MAX_DETAIL_EXAMPLES]
            ]
            min_value = float(weights[nonpositive_mask].min())
            findings.append(
                DiagnosticFinding(
                    code=NONPOSITIVE_WEIGHTS,
                    severity=Severity.CERTAIN_ISSUE,
                    message=(
                        f"La colonne de poids '{design.weight}' contient "
                        f"{n_nonpositive} poids nul(s) ou négatif(s). Un poids "
                        "de sondage doit être strictement positif."
                    ),
                    details={
                        "column": design.weight,
                        "n_nonpositive": n_nonpositive,
                        "min_value": min_value,
                        "row_positions": examples,
                    },
                )
            )

    # ── Strates avec une seule UPE ─────────────────────────────────────
    if design.strata is not None:
        strata = df[design.strata]
        if design.cluster is not None:
            cluster = df[design.cluster]
            # Une UPE est identifiée par (strate, grappe) ; on compte les
            # grappes distinctes dans chaque strate.
            psu_counts = (
                pd.DataFrame({"strata": strata, "cluster": cluster})
                .dropna(subset=["strata", "cluster"])
                .groupby("strata", sort=True)["cluster"]
                .nunique()
            )
        else:
            # Sans grappe déclarée, chaque ligne est sa propre UPE.
            psu_counts = strata.dropna().value_counts()

        single_psu = [str(level) for level, count in psu_counts.items() if int(count) == 1]
        if single_psu:
            findings.append(
                DiagnosticFinding(
                    code=SINGLE_PSU_STRATUM,
                    severity=Severity.PROBABLE_ISSUE,
                    message=(
                        f"{len(single_psu)} strate(s) de '{design.strata}' ne "
                        "contiennent qu'une seule unité primaire "
                        "d'échantillonnage (UPE). L'estimation de la variance "
                        "par strate est impossible sans ajustement "
                        "(option lonely.psu de survey)."
                    ),
                    details={
                        "strata_column": design.strata,
                        "cluster_column": design.cluster,
                        "n_strata_affected": len(single_psu),
                        "strata": single_psu,
                    },
                )
            )

    return findings
