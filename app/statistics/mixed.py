"""Modèles à effets mixtes - GLMM via R (Phase 19).
Implémente : GLMM (Generalized Linear Mixed Models) via le pont R.
"""
from __future__ import annotations

import platform
from typing import Literal

import numpy as np
import pandas as pd

from app.diagnostics.checks_mixed import run_all_mixed_diagnostics
from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, register_method


# ============================================================================
# 2. Modèle Linéaire Généralisé à Effets Mixtes (GLMM via R)
# ============================================================================


def run_glmm(
    df: pd.DataFrame,
    outcome: str,
    fixed: list[str],
    group: str,
    family: Literal["gaussian", "binomial", "poisson"] = "binomial",
) -> AnalysisResult:
    """Ajuste un modèle linéaire généralisé à effets mixtes (GLMM) via le pont R.

    Utilise lme4::glmer. Nécessite que R et le package 'lme4' soient installés.
    Limité à 50 000 observations pour des raisons de performance (T22).

    Args:
        df: DataFrame contenant les données.
        outcome: Nom de la variable cible.
        fixed: Liste des noms des variables prédictives fixes.
        group: Nom de la variable de regroupement (effet aléatoire).
        family: Famille de distribution ("gaussian", "binomial", "poisson").

    Returns:
        AnalysisResult avec les effets fixes, composantes de variance, etc.
    """
    if df is None:
        raise ValueError("L'exécution de cette fonction nécessite un DataFrame (df) valide.")
    if len(df) > 50_000:
        raise ValueError(
            "Le modèle GLMM via R est limité à 50 000 observations pour des raisons "
            "de performance. Veuillez échantillonner vos données ou utiliser une "
            "méthode alternative."
        )

    from app.r_bridge.bridge import call_r_script

    payload = {
        "data": df.to_dict(orient="list"),
        "outcome": outcome,
        "fixed": fixed,
        "group": group,
        "family": family,
    }

    r_result = call_r_script("glmm.R", payload)

    if "error" in r_result:
        raise RuntimeError(f"Le modèle GLMM a échoué via le pont R : {r_result['error']}")

    estimates = r_result["coefficients"]
    standard_errors = r_result["standard_errors"]
    p_values = r_result["p_values"]

    # Intervalles de confiance approximatifs (Estimate +/- 1.96 * SE)
    confidence_intervals = {}
    for term in estimates:
        if term in standard_errors and standard_errors[term] is not None:
            se = float(standard_errors[term])
            est = float(estimates[term])
            confidence_intervals[term] = (est - 1.96 * se, est + 1.96 * se)

    model_metrics = {
        "method_family": "mixed_effects",
        "log_likelihood": float(r_result["log_likelihood"]),
        "aic": float(r_result["aic"]),
        "bic": float(r_result["bic"]),
        "n_obs": int(r_result["n_obs"]),
        "n_groups": int(r_result["n_groups"]),
        "variance_group": float(r_result["variance_group"]) if r_result["variance_group"] else np.nan,
        "tables": {
            "fitted_curve": [
                {"index": i, "fitted_prob": float(r_result["fitted_values"][i]) if "fitted_values" in r_result else None, "observed": int(df[outcome].iloc[i])}
                for i in range(min(len(df), len(r_result.get("fitted_values", []))))
            ] if "fitted_values" in r_result else []
        }
    }

    # Diagnostics (T19.4) - créer un objet résultat minimal pour les diagnostics
    class RResult:
        def __init__(self, r_result, df, outcome, fixed, group):
            self.resid = np.array(r_result.get("residuals", []))
            self.fittedvalues = np.array(r_result.get("fitted_values", []))
            self.converged = r_result.get("converged", True)
            self.mle_retvals = {"converged": r_result.get("converged", True)}
            self.cov_re = None
            self.scale = r_result.get("variance_group", np.nan)
            self.model = type('Model', (), {
                'exog': np.column_stack([np.ones(len(df)), df[fixed].values]),
                'data': type('Data', (), {'orig_exog': np.column_stack([np.ones(len(df)), df[fixed].values])})()
            })()
    
    r_result_obj = RResult(r_result, df, outcome, fixed, group)
    diagnostics = run_all_mixed_diagnostics(r_result_obj, df=df, group_var=group)

    warnings = []
    if not r_result.get("converged", True):
        warnings.append(
            "Le modèle n'a pas convergé de manière optimale. "
            "Envisagez de simplifier la structure des effets aléatoires ou de centrer les prédicteurs."
        )
    if r_result.get("warning"):
        warnings.append(r_result["warning"])

    if len(df) > 40_000:
        warnings.append(
            "Le jeu de données est proche de la limite de 50 000 lignes imposée "
            "pour l'exécution R. Les temps de calcul peuvent augmenter significativement."
        )

    generated_code = f"""import pandas as pd
# Ce modèle utilise le pont R (lme4::glmer) pour garantir la stabilité de l'estimation.
# df = pd.read_csv("CHEMIN_VERS_VOS_DONNEES.csv")
# L'exécution réelle est déléguée à R.
"""

    return AnalysisResult(
        method="glmm_regression",
        dataset_id="in_memory",
        variables={
            outcome: {"role": "outcome"},
            **{p: {"role": "predictor"} for p in fixed},
            group: {"role": "group"},
        },
        sample_size=int(r_result["n_obs"]),
        preprocessing=[f"Famille: {family}", "Effet aléatoire: intercept par groupe"],
        estimates=estimates,
        standard_errors=standard_errors,
        confidence_intervals=confidence_intervals,
        p_values=p_values,
        model_metrics=model_metrics,
        diagnostics=diagnostics,
        warnings=warnings,
        assumptions_checked=[
            "Distribution de la famille spécifiée appropriée",
            "Indépendance entre les groupes",
            "Linéarité des prédicteurs fixes dans l'échelle du lien",
        ],
        generated_code=generated_code,
        execution_log=["Modèle GLMM ajusté avec succès via le pont R (lme4)"],
        software_versions={
            "python": platform.python_version(),
            "R": "utilisé via r_bridge (lme4)",
        },
    )


# ============================================================================
# Enregistrement dans le registre (V2 §7.1)
# ============================================================================

register_method(
    MethodSpec(
        method_id="glmm_regression",
        label_fr="Modèle Linéaire Généralisé à Effets Mixtes (GLMM)",
        family="mixed",
        engine="r",
        outcome_types=["binary", "count", "continuous"],
        predictor_types=["continuous", "categorical"],
        min_sample_size=30,
        assumptions=[
            "Distribution de la famille spécifiée appropriée",
            "Indépendance entre les groupes",
            "Linéarité des prédicteurs fixes dans l'échelle du lien",
        ],
        reference_impl="lme4::glmer",
        r_reference="lme4::glmer",
        phase=19,
        extra=None,
        default_params={"family": "binomial"},
    ),
    run_glmm,
)