"""Modèles à effets mixtes (linéaires et généralisés) V2.
Implémente : LMM (MixedLM) et GLMM (MixedGLM).
"""
from __future__ import annotations

import platform
from typing import Any, Literal

import numpy as np
import pandas as pd
import statsmodels
import statsmodels.api as sm
import statsmodels.formula.api as smf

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
    """Construit une formule Patsy sécurisée (sans partie aléatoire)."""
    predictors_formula = " + ".join(_safe_var_name(p) for p in predictors)
    return f"{_safe_var_name(outcome)} ~ {predictors_formula}"


# ============================================================================
# 1. Modèle à Effets Mixtes Linéaire (LMM)
# ============================================================================


def run_linear_mixed_model(
    df: pd.DataFrame,
    outcome: str,
    fixed: list[str] | None = None,
    fixed_predictors: list[str] | None = None,
    group: str | None = None,
    group_var: str | None = None,
    random_slopes: list[str] | None = None,
    reml: bool = True,
) -> AnalysisResult:
    """Ajuste un modèle linéaire à effets mixtes (LMM).

    Permet de modéliser des données groupées/hiérarchiques (ex: élèves dans
    des classes, mesures répétées sur des individus).

    Args:
        df: DataFrame contenant les données.
        outcome: Nom de la variable cible continue.
        fixed: Liste des noms des variables prédictives fixes (nouveau nom).
        fixed_predictors: Liste des noms des variables prédictives fixes (ancien nom, déprécié).
        group: Nom de la variable de regroupement (effet aléatoire) (nouveau nom).
        group_var: Nom de la variable de regroupement (effet aléatoire) (ancien nom, déprécié).
        random_slopes: Liste optionnelle des prédicteurs avec pente aléatoire.
        reml: Utiliser REML (True) ou ML (False) pour l'estimation.

    Returns:
        AnalysisResult avec effets fixes, composantes de variance, ICC, etc.
    """
    # Compatibilité ascendante : supporter les deux noms de paramètres
    if fixed is None and fixed_predictors is not None:
        fixed = fixed_predictors
    if group is None and group_var is not None:
        group = group_var
    
    if fixed is None:
        raise ValueError("Le paramètre 'fixed' (ou 'fixed_predictors') est requis.")
    if group is None:
        raise ValueError("Le paramètre 'group' (ou 'group_var') est requis.")

    if df is None:
        raise ValueError("L'exécution de cette fonction nécessite un DataFrame (df) valide.")
    if outcome not in df.columns:
        raise ValueError(f"La variable '{outcome}' n'existe pas dans le DataFrame.")
    if group not in df.columns:
        raise ValueError(f"La variable de groupe '{group}' n'existe pas dans le DataFrame.")
    for pred in fixed:
        if pred not in df.columns:
            raise ValueError(f"Le prédicteur '{pred}' n'existe pas dans le DataFrame.")

    # Construire la formule fixe
    fixed_formula = _build_formula(outcome, fixed)

    # Construire la formule des effets aléatoires
    re_formula = "1"
    if random_slopes:
        # Format: "1 + x1 + x2" pour intercept + pentes aléatoires
        re_formula = "1 + " + " + ".join(random_slopes)

    # Ajuster le modèle MixedLM
    model = smf.mixedlm(
        fixed_formula,
        data=df,
        groups=df[group],
        re_formula=re_formula,
    )
    result = model.fit(reml=reml, disp=False)

    # Extraire les effets fixes
    estimates = result.fe_params.to_dict()
    standard_errors = result.bse_fe.to_dict()
    p_values = result.pvalues.to_dict()

    # Intervalles de confiance pour les effets fixes
    ci = result.conf_int()
    confidence_intervals = {}
    for idx in estimates.keys():
        if idx in ci.index:
            confidence_intervals[idx] = (float(ci.loc[idx, 0]), float(ci.loc[idx, 1]))

    # Composantes de variance (effets aléatoires)
    random_effects_variance: dict[str, Any] = {
        "group_var": group,
        "variance_intercept": float(result.cov_re.iloc[0, 0]) if result.cov_re is not None else np.nan,
        "variance_residual": float(result.scale),
    }

    # Ajouter les variances des pentes aléatoires si présentes
    if random_slopes and result.cov_re is not None:
        for i, slope in enumerate(random_slopes):
            if i + 1 < result.cov_re.shape[0]:
                random_effects_variance[f"variance_{slope}"] = float(result.cov_re.iloc[i + 1, i + 1])

    # Calcul de l'ICC (Intraclass Correlation Coefficient)
    var_group = float(random_effects_variance["variance_intercept"])
    var_residual = float(random_effects_variance["variance_residual"])
    icc = var_group / (var_group + var_residual) if (var_group + var_residual) > 0 else np.nan

    # Calcul robuste de l'AIC et du BIC (équivalent à lme4 pour les fits REML)
    # k_params = nombre d'effets fixes + 2 (variance de l'effet aléatoire + variance résiduelle)
    llf = float(result.llf)
    n_obs = int(result.nobs)
    k_fe = len(result.fe_params)
    k_re = 2  # variance intercept + variance résiduelle (toujours 2 pour LMM)
    k_params = k_fe + k_re

    aic = float(-2 * llf + 2 * k_params)
    bic = float(-2 * llf + k_params * np.log(n_obs))

    # Courbe ajustée pour fitted_curve (spec T18.4/T19)
    if len(fixed) >= 1:
        pred = fixed[0]
        x_vals = np.linspace(df[pred].min(), df[pred].max(), 100)
        x_df = pd.DataFrame({pred: x_vals})
        for p in fixed[1:]:
            x_df[p] = df[p].mean()
        # Pour les effets aléatoires, on utilise la moyenne (effets marginaux)
        y_fitted = result.predict(x_df)
        fitted_curve = [
            {"x": float(x), "fitted": float(y)}
            for x, y in zip(x_vals, y_fitted)
        ]
    else:
        fitted_curve = []

    # Métriques du modèle
    model_metrics = {
        "method_family": "mixed_effects",
        "log_likelihood": llf,
        "aic": aic,
        "bic": bic,
        "n_obs": n_obs,
        "n_groups": int(result.n_groups) if hasattr(result, "n_groups") else int(df[group].nunique()),
        "icc": float(icc),
        "reml": reml,
        "random_effects": random_effects_variance,
        "tables": {
            "fitted_curve": fitted_curve,
        }
    }

    # Diagnostics (T19.4)
    diagnostics = run_all_mixed_diagnostics(result, df=df, group_var=group)

    generated_code = f"""import pandas as pd
import statsmodels.formula.api as smf

df = pd.read_csv("CHEMIN_VERS_VOS_DONNEES.csv")
formula = "{fixed_formula}"
re_formula = "{re_formula}"
model = smf.mixedlm(formula, data=df, groups=df["{group}"], re_formula=re_formula).fit(reml={reml})
print(model.summary())
print("\\nComposantes de variance:")
print(model.cov_re)
print(f"\\nICC: {{model.cov_re.iloc[0, 0] / (model.cov_re.iloc[0, 0] + model.scale):.4f}}")
"""

    return AnalysisResult(
        method="mixed_effects_regression",
        dataset_id="in_memory",
        variables={
            outcome: {"role": "outcome"},
            **{p: {"role": "predictor"} for p in fixed},
            group: {"role": "group"},
        },
        sample_size=n_obs,
        preprocessing=[f"Modèle ajusté avec {'REML' if reml else 'ML'}, groupe: {group}, effets aléatoires: {re_formula}"],
        estimates=estimates,
        standard_errors=standard_errors,
        confidence_intervals=confidence_intervals,
        p_values=p_values,
        model_metrics=model_metrics,
        diagnostics=diagnostics,
        warnings=[],
        assumptions_checked=[
            "Normalité des effets aléatoires",
            "Normalité des résidus",
            "Homoscédasticité des résidus",
            "Indépendance entre groupes",
        ],
        generated_code=generated_code,
        execution_log=["Modèle à effets mixtes (LMM) ajusté avec succès"],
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
        method_id="mixed_effects_regression",
        label_fr="Modèle Linéaire à Effets Mixtes (LMM)",
        family="mixed",
        engine="python",
        outcome_types=["continuous"],
        predictor_types=["continuous", "categorical"],
        min_sample_size=30,
        assumptions=[
            "Normalité des effets aléatoires",
            "Normalité des résidus",
            "Homoscédasticité des résidus",
            "Indépendance entre groupes",
        ],
        reference_impl="statsmodels.formula.api.mixedlm",
        r_reference="lme4::lmer",
        phase=19,
        extra=None,
        default_params={"random_slopes": None, "reml": True},
    ),
    run_linear_mixed_model,
)


# Alias pour rétrocompatibilité
run_mixed_effects_regression = run_linear_mixed_model