"""Diagnostics spécifiques aux modèles mixtes et longitudinaux (Phase 19).

Implémente les vérifications déterministes pour les modèles à effets mixtes
(LMM, GEE) : convergence, singularité, structure de groupes.

Conforme à V2 §7.6 (catalogue des codes de diagnostic).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.diagnostics.models import DiagnosticFinding, Severity


# ============================================================================
# 1. Vérification de la convergence
# ============================================================================


def check_mixed_convergence(result) -> list[DiagnosticFinding]:
    """Vérifie que le modèle mixte a convergé correctement.

    Détecte :
    - Non-convergence de l'optimiseur (code de convergence non nul)
    - Avertissements de convergence dans le summary
    - Valeurs aberrantes dans les composantes de variance

    Args:
        result: Objet résultat de statsmodels MixedLM ou GEE.

    Returns:
        Liste de DiagnosticFinding (vide si tout va bien).

    Seuils et sources :
    - Code de convergence != 0 : documentation statsmodels
    - Hessian non défini positif : indicateur de singularité
    """
    findings: list[DiagnosticFinding] = []

    # Vérifier le code de convergence (statsmodels MixedLM)
    if hasattr(result, "converged"):
        if not result.converged:
            findings.append(
                DiagnosticFinding(
                    code="NONCONVERGENCE",
                    severity=Severity.CERTAIN_ISSUE,
                    message=(
                        "Le modèle à effets mixtes n'a pas convergé. "
                        "Les résultats peuvent être non fiables. "
                        "Envisagez de simplifier la structure des effets aléatoires "
                        "ou d'augmenter le nombre maximal d'itérations."
                    ),
                    details={"converged": False},
                )
            )

    # Vérifier les messages d'optimisation (statsmodels GEE)
    if hasattr(result, "model") and hasattr(result.model, "history"):
        history = result.model.history
        if history and "error" in str(history).lower():
            findings.append(
                DiagnosticFinding(
                    code="NONCONVERGENCE",
                    severity=Severity.CERTAIN_ISSUE,
                    message=(
                        "Des erreurs ont été détectées durant l'optimisation du modèle. "
                        "Vérifiez la spécification du modèle et la qualité des données."
                    ),
                    details={"history": str(history)[:500]},
                )
            )

    # Vérifier si des composantes de variance sont négatives (anormal)
    if hasattr(result, "cov_re") and result.cov_re is not None:
        try:
            var_values = np.diag(result.cov_re.values)
            if np.any(var_values < 0):
                findings.append(
                    DiagnosticFinding(
                        code="NONCONVERGENCE",
                        severity=Severity.PROBABLE_ISSUE,
                        message=(
                            "Des composantes de variance négatives ont été détectées. "
                            "Cela indique généralement un problème de convergence "
                            "ou une structure de modèle inadaptée."
                        ),
                        details={
                            "negative_variances": [
                                float(v) for v in var_values if v < 0
                            ]
                        },
                    )
                )
        except (AttributeError, TypeError):
            pass

    return findings


# ============================================================================
# 2. Détection d'ajustement singulier
# ============================================================================


def check_singular_fit(result) -> list[DiagnosticFinding]:
    """Détecte un ajustement singulier (effet aléatoire dégénéré).

    Un modèle mixte est singulier lorsque la variance d'un effet aléatoire
    est estimée à zéro (ou quasi-zéro), ce qui signifie que l'effet aléatoire
    n'apporte rien au modèle.

    Args:
        result: Objet résultat de statsmodels MixedLM.

    Returns:
        Liste de DiagnosticFinding (vide si pas de singularité).

    Seuils et sources :
    - Variance < 1e-6 : documentation lme4 (Bates et al., 2015)
    - Condition number > 1e6 : indicateur de singularité numérique
    """
    findings: list[DiagnosticFinding] = []

    # Vérifier les composantes de variance (MixedLM)
    if hasattr(result, "cov_re") and result.cov_re is not None:
        try:
            var_values = np.diag(result.cov_re.values)
            # Seuil : variance < 1e-6 (source : lme4 documentation)
            singular_threshold = 1e-6
            near_singular_threshold = 1e-4

            near_singular_vars = [
                float(v) for v in var_values
                if 0 <= v < near_singular_threshold
            ]
            singular_vars = [
                float(v) for v in var_values if v < singular_threshold
            ]

            if singular_vars:
                findings.append(
                    DiagnosticFinding(
                        code="SINGULAR_FIT",
                        severity=Severity.PROBABLE_ISSUE,
                        message=(
                            "Le modèle présente un ajustement singulier : "
                            f"{len(singular_vars)} composante(s) de variance "
                            "estimée(s) à zéro. L'effet aléatoire correspondant "
                            "n'apporte rien au modèle. Envisagez de le retirer "
                            "ou de simplifier la structure des effets aléatoires."
                        ),
                        details={
                            "singular_variances": singular_vars,
                            "threshold": singular_threshold,
                        },
                    )
                )
            elif near_singular_vars:
                findings.append(
                    DiagnosticFinding(
                        code="SINGULAR_FIT",
                        severity=Severity.WARNING,
                        message=(
                            "Le modèle présente des signes d'ajustement quasi-singulier : "
                            f"{len(near_singular_vars)} composante(s) de variance "
                            "très faible(s). Surveillez la stabilité des estimations."
                        ),
                        details={
                            "near_singular_variances": near_singular_vars,
                            "threshold": near_singular_threshold,
                        },
                    )
                )

            # Vérifier le condition number de la matrice de variance-covariance
            if len(var_values) > 0:
                max_var = max(var_values)
                min_var = min(v for v in var_values if v > 0) if any(v > 0 for v in var_values) else 1e-10
                if min_var > 0:
                    condition_number = max_var / min_var
                    # Seuil : condition number > 1e6 (source : littérature numérique)
                    if condition_number > 1e6:
                        findings.append(
                            DiagnosticFinding(
                                code="SINGULAR_FIT",
                                severity=Severity.WARNING,
                                message=(
                                    "Le condition number de la matrice de variance-covariance "
                                    f"est élevé ({condition_number:.2e}), ce qui indique "
                                    "une possible instabilité numérique."
                                ),
                                details={
                                    "condition_number": float(condition_number),
                                    "threshold": 1e6,
                                },
                            )
                        )
        except (AttributeError, TypeError, ValueError):
            pass

    return findings


# ============================================================================
# 3. Vérification de la structure de groupes
# ============================================================================


def check_group_structure(
    df: pd.DataFrame,
    group_var: str,
    min_groups: int = 5,
    min_group_size: int = 2,
) -> list[DiagnosticFinding]:
    """Vérifie que la structure de groupes est adéquate pour un modèle mixte.

    Détecte :
    - Nombre de groupes trop faible (< 5 par défaut)
    - Groupes de taille 1 (impossible d'estimer un effet aléatoire)
    - Groupes de taille très faible (< 2 par défaut)

    Args:
        df: DataFrame contenant les données.
        group_var: Nom de la colonne de regroupement.
        min_groups: Nombre minimum de groupes recommandé (défaut : 5).
        min_group_size: Taille minimale recommandée par groupe (défaut : 2).

    Returns:
        Liste de DiagnosticFinding (vide si structure adéquate).

    Seuils et sources :
    - < 5 groupes : littérature sur modèles mixtes (Gelman & Hill, 2007)
    - Groupes de taille 1 : impossibilité théorique d'estimer la variance
    """
    findings: list[DiagnosticFinding] = []

    if group_var not in df.columns:
        findings.append(
            DiagnosticFinding(
                code="SMALL_GROUP_SIZE",
                severity=Severity.CERTAIN_ISSUE,
                message=(
                    f"La variable de groupe '{group_var}' n'existe pas dans le DataFrame."
                ),
                details={"group_var": group_var},
            )
        )
        return findings

    # Compter les groupes et leurs tailles
    group_counts = df[group_var].value_counts()
    n_groups = len(group_counts)
    group_sizes = group_counts.values

    # Vérifier le nombre total de groupes
    if n_groups < min_groups:
        findings.append(
            DiagnosticFinding(
                code="SMALL_GROUP_SIZE",
                severity=Severity.WARNING,
                message=(
                    f"Le nombre de groupes est faible ({n_groups} groupes). "
                    f"Un minimum de {min_groups} groupes est recommandé pour "
                    "estimer fiablement la variance des effets aléatoires. "
                    "Les résultats doivent être interprétés avec prudence."
                ),
                details={
                    "n_groups": n_groups,
                    "min_recommended": min_groups,
                },
            )
        )

    # Vérifier les groupes de taille 1
    size_one_groups = group_counts[group_counts == 1]
    if len(size_one_groups) > 0:
        findings.append(
            DiagnosticFinding(
                code="GROUP_SIZE_ONE",
                severity=Severity.PROBABLE_ISSUE,
                message=(
                    f"{len(size_one_groups)} groupe(s) ne contient(ent) qu'une seule "
                    "observation. Il est impossible d'estimer un effet aléatoire "
                    "pour ces groupes. Envisagez de les exclure ou de regrouper "
                    "les observations."
                ),
                details={
                    "n_groups_size_one": len(size_one_groups),
                    "group_ids": size_one_groups.index.tolist()[:10],  # Limiter à 10
                },
            )
        )

    # Vérifier les groupes de très petite taille
    small_groups = group_counts[group_counts < min_group_size]
    if len(small_groups) > 0 and len(small_groups) != len(size_one_groups):
        # Exclure les groupes de taille 1 déjà signalés
        small_groups_excl_one = small_groups[small_groups > 1]
        if len(small_groups_excl_one) > 0:
            findings.append(
                DiagnosticFinding(
                    code="SMALL_GROUP_SIZE",
                    severity=Severity.WARNING,
                    message=(
                        f"{len(small_groups_excl_one)} groupe(s) ont une taille "
                        f"inférieure à {min_group_size}. Les estimations pour ces "
                        "groupes peuvent être instables."
                    ),
                    details={
                        "n_small_groups": len(small_groups_excl_one),
                        "min_group_size": min_group_size,
                    },
                )
            )

    return findings


# ============================================================================
# 4. Fonction pratique : exécuter tous les diagnostics mixtes
# ============================================================================


def run_all_mixed_diagnostics(
    result,
    df: pd.DataFrame | None = None,
    group_var: str | None = None,
) -> list[DiagnosticFinding]:
    """Exécute tous les diagnostics pertinents pour un modèle mixte.

    Combine :
    - check_mixed_convergence
    - check_singular_fit
    - check_group_structure (si df et group_var fournis)

    Args:
        result: Objet résultat de statsmodels MixedLM ou GEE.
        df: DataFrame contenant les données (optionnel, requis pour check_group_structure).
        group_var: Nom de la colonne de regroupement (optionnel).

    Returns:
        Liste combinée de tous les DiagnosticFinding détectés.
    """
    findings: list[DiagnosticFinding] = []

    # Diagnostics toujours applicables
    findings.extend(check_mixed_convergence(result))
    findings.extend(check_singular_fit(result))

    # Diagnostic de structure de groupes (si données fournies)
    if df is not None and group_var is not None:
        findings.extend(check_group_structure(df, group_var))

    return findings