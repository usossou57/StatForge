"""Modèles GEE (Generalized Estimating Equations) V2.
Implémente : GEE pour données longitudinales / mesures répétées.
"""
from __future__ import annotations

import platform
from typing import Literal

import numpy as np
import pandas as pd
import statsmodels
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.genmod import families
from statsmodels.genmod.cov_struct import (
    Autoregressive,
    Exchangeable,
    Independence,
    Unstructured,
)

from app.diagnostics.checks_mixed import run_all_mixed_diagnostics
from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, register_method


def _safe_var_name(name: str) -> str:
    """Entoure un nom de variable de Q('...') s'il contient des caractères spéciaux."""
    if any(c in name for c in " -+*/^&|<>!@#$%?") or " " in name:
        escaped_name = name.replace("'", "\\'")
        return f"Q('{escaped_name}')"
    return name


def _build_formula(outcome: str, predictors: list[str]) -> str:
    """Construit une formule Patsy sécurisée."""
    predictors_formula = " + ".join(_safe_var_name(p) for p in predictors)
    return f"{_safe_var_name(outcome)} ~ {predictors_formula}"


# ============================================================================
# Régression GEE (Generalized Estimating Equations)
# ============================================================================


def run_gee_regression(
    df: pd.DataFrame,
    outcome: str,
    predictors: list[str],
    group_var: str,
    time_var: str | None = None,
    family: Literal["gaussian", "binomial", "poisson", "gamma"] = "gaussian",
    cov_struct: Literal["independence", "exchangeable", "ar-1", "unstructured"] = "exchangeable",
    link: str | None = None,
) -> AnalysisResult:
    """Ajuste un modèle GEE pour données longitudinales / mesures répétées.

    Les GEE modélisent la moyenne marginale de la réponse tout en tenant compte
    de la corrélation intra-sujet via une matrice de corrélation de travail.

    Args:
        df: DataFrame contenant les données.
        outcome: Nom de la variable cible.
        predictors: Liste des noms des variables prédictives.
        group_var: Nom de la variable d'identification des sujets/groupes.
        time_var: Nom de la variable temporelle (requis pour AR-1).
        family: Famille de distribution ("gaussian", "binomial", "poisson", "gamma").
        cov_struct: Structure de corrélation de travail.
            - "independence" : pas de corrélation
            - "exchangeable" : corrélation constante entre mesures (compound symmetry)
            - "ar-1" : corrélation autoregressive d'ordre 1 (nécessite time_var)
            - "unstructured" : corrélation libre (beaucoup de paramètres)
        link: Fonction de lien (optionnel, par défaut selon la famille).

    Returns:
        AnalysisResult avec coefficients, erreurs standards robustes, QIC, etc.
    """
    if df is None:
        raise ValueError("L'exécution de cette fonction nécessite un DataFrame (df) valide.")
    if outcome not in df.columns:
        raise ValueError(f"La variable '{outcome}' n'existe pas dans le DataFrame.")
    if group_var not in df.columns:
        raise ValueError(f"La variable de groupe '{group_var}' n'existe pas dans le DataFrame.")
    for pred in predictors:
        if pred not in df.columns:
            raise ValueError(f"Le prédicteur '{pred}' n'existe pas dans le DataFrame.")
    if cov_struct == "ar-1" and time_var is None:
        raise ValueError("La structure AR-1 nécessite une variable temporelle (time_var).")

    # Construire la formule
    formula = _build_formula(outcome, predictors)

    # Mapper la famille
    family_map = {
        "gaussian": families.Gaussian,
        "binomial": families.Binomial,
        "poisson": families.Poisson,
        "gamma": families.Gamma,
    }
    if family not in family_map:
        raise ValueError(f"Famille non supportée: {family}")

    # Gérer le lien
    family_kwargs = {}
    if link is not None:
        from statsmodels.genmod.families import links
        link_map = {
            "identity": links.Identity,
            "log": links.Log,
            "logit": links.Logit,
            "probit": links.Probit,
            "inverse": links.InversePower,
        }
        if link in link_map:
            family_kwargs["link"] = link_map[link]()

    fam = family_map[family](**family_kwargs)

    # Mapper la structure de corrélation
    cov_struct_map = {
        "independence": Independence,
        "exchangeable": Exchangeable,
        "ar-1": lambda: Autoregressive(grid=False),
        "unstructured": Unstructured,
    }
    if cov_struct not in cov_struct_map:
        raise ValueError(f"Structure de corrélation non supportée: {cov_struct}")

    cov_struct_obj = cov_struct_map[cov_struct]()

    # Ajuster le modèle GEE
    model = smf.gee(
        formula,
        data=df,
        groups=df[group_var],
        family=fam,
        cov_struct=cov_struct_obj,
        time=time_var if time_var is not None else None,
    )
    result = model.fit()

    # Extraire les résultats
    estimates = result.params.to_dict()
    standard_errors = result.bse.to_dict()  # Erreurs standards robustes (sandwich)
    p_values = result.pvalues.to_dict()

    # Intervalles de confiance
    ci = result.conf_int()
    confidence_intervals = {
        idx: (float(row[0]), float(row[1])) for idx, row in ci.iterrows()
    }

    # Métriques spécifiques GEE
    # QIC (Quasi-likelihood under the Independence model Criterion)
    # Approximation : QIC ≈ -2 * quasi_loglik + 2 * p
    # statsmodels ne fournit pas directement QIC, on calcule une approximation
    n_obs = int(result.nobs)
    n_groups = int(df[group_var].nunique())
    k_params = len(estimates)

    # Quasi-log-likelihood approximatif via la déviance
    quasi_loglik = -result.deviance / 2 if hasattr(result, "deviance") else np.nan
    qic = float(-2 * quasi_loglik + 2 * k_params) if not np.isnan(quasi_loglik) else np.nan

    # Paramètre de corrélation estimé (pour exchangeable et AR-1)
    corr_params = {}
    if hasattr(result, "cov_struct") and hasattr(result.cov_struct, "update"):
        try:
            if cov_struct == "exchangeable":
                corr_params["association"] = float(result.cov_struct.dep_params) if hasattr(result.cov_struct, "dep_params") else np.nan
            elif cov_struct == "ar-1":
                corr_params["ar_coefficient"] = float(result.cov_struct.dep_params) if hasattr(result.cov_struct, "dep_params") else np.nan
        except Exception:
            pass

    # Courbe ajustée pour fitted_curve
    if len(predictors) >= 1:
        pred = predictors[0]
        x_vals = np.linspace(df[pred].min(), df[pred].max(), 100)
        x_df = pd.DataFrame({pred: x_vals})
        for p in predictors[1:]:
            x_df[p] = df[p].mean()
        y_fitted = result.predict(x_df)
        fitted_curve = [
            {"x": float(x), "fitted": float(y)}
            for x, y in zip(x_vals, y_fitted)
        ]
    else:
        fitted_curve = []

    model_metrics = {
        "method_family": "gee",
        "family": family,
        "cov_struct": cov_struct,
        "scale": float(result.scale) if hasattr(result, "scale") else np.nan,
        "deviance": float(result.deviance) if hasattr(result, "deviance") else np.nan,
        "qic": qic,
        "n_obs": n_obs,
        "n_groups": n_groups,
        "n_params": k_params,
        "correlation_params": corr_params,
        "tables": {
            "fitted_curve": fitted_curve,
        }
    }

    # Diagnostics (T19.4)
    diagnostics = run_all_mixed_diagnostics(result, df=df, group_var=group_var)

    generated_code = f"""import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.genmod import families
from statsmodels.genmod.cov_struct import {cov_struct_obj.__class__.__name__}

df = pd.read_csv("CHEMIN_VERS_VOS_DONNEES.csv")
formula = "{formula}"

# Structure de corrélation
cov_struct = {cov_struct_obj.__class__.__name__}()

# Modèle GEE
model = smf.gee(
    formula,
    data=df,
    groups=df["{group_var}"],
    family=families.{family_map[family].__name__}(),
    cov_struct=cov_struct,
).fit()

print(model.summary())
"""

    return AnalysisResult(
        method="gee_regression",
        dataset_id="in_memory",
        variables={
            outcome: {"role": "outcome"},
            **{p: {"role": "predictor"} for p in predictors},
            group_var: {"role": "group"},
            **({time_var: {"role": "time"}} if time_var else {}),
        },
        sample_size=n_obs,
        preprocessing=[
            f"Famille: {family}",
            f"Structure de corrélation: {cov_struct}",
            f"Groupe: {group_var}",
        ],
        estimates=estimates,
        standard_errors=standard_errors,
        confidence_intervals=confidence_intervals,
        p_values=p_values,
        model_metrics=model_metrics,
        diagnostics=diagnostics,
        warnings=[
            "Les erreurs standards sont robustes (sandwich estimator).",
            "La structure de corrélation de travail n'affecte pas la consistance des estimateurs, "
            "mais influence leur efficacité.",
        ],
        assumptions_checked=[
            "Spécification correcte de la moyenne marginale",
            "Indépendance entre sujets/groupes",
            "Structure de corrélation de travail appropriée (pour l'efficacité)",
        ],
        generated_code=generated_code,
        execution_log=["Modèle GEE ajusté avec succès"],
        software_versions={
            "python": platform.python_version(),
            "statsmodels": statsmodels.__version__,
        },
    )


# ============================================================================
# Enregistrement dans le registre (V2 §7.1)
# ============================================================================

register_method(
    MethodSpec(
        method_id="gee_regression",
        label_fr="Modèle GEE (Mesures Répétées)",
        family="longitudinal",
        engine="python",
        outcome_types=["continuous", "binary", "count"],
        predictor_types=["continuous", "categorical"],
        min_sample_size=30,
        assumptions=[
            "Spécification correcte de la moyenne marginale",
            "Indépendance entre sujets/groupes",
            "Structure de corrélation de travail appropriée",
        ],
        reference_impl="statsmodels.genmod.generalized_estimating_equations.GEE",
        r_reference="geepack::geeglm",
        phase=19,
        extra=None,
        default_params={
            "family": "gaussian",
            "cov_struct": "exchangeable",
        },
    ),
    run_gee_regression,
)