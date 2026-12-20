"""CFA/SEM via R (lavaan) V2.
Implémente : Analyse Factorielle Confirmatoire (CFA) et Modèles d'Équations Structurelles (SEM).
"""
from __future__ import annotations

import platform
from typing import Any, Literal

import numpy as np
import pandas as pd

from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, register_method

# ============================================================================
# 1. CFA (Analyse Factorielle Confirmatoire)
# ============================================================================

CFA_SPEC = MethodSpec(
    method_id="cfa",
    label_fr="Analyse Factorielle Confirmatoire (CFA)",
    family="multivariate",
    engine="r",
    outcome_types=["continuous"],
    predictor_types=[],
    min_sample_size=100,
    assumptions=[
        "Variables continues",
        "Distribution normale multivariée",
        "Modèle correctement spécifié",
        "Taille d'échantillon suffisante",
    ],
    reference_impl="lavaan::cfa",
    r_reference="lavaan::cfa",
    phase=20,
    extra=None,  # Dépendance R
    default_params={"estimator": "ML", "missing": "listwise"},
)


def _generate_cfa_code(
    df_var: str,
    model_syntax: str,
    estimator: str,
    missing: str,
) -> str:
    return f"""import pandas as pd
# Ce modèle utilise le pont R (lavaan) pour CFA/SEM
# df = pd.read_csv("donnees.csv")
df = {df_var}

# La syntaxe lavaan est fournie par l'utilisateur
model_syntax = \"\"\"{model_syntax}\"\"\"

# L'exécution réelle est déléguée à R via le pont.
# Voir app/r_bridge/scripts/sem.R
"""


def run_cfa(
    df: pd.DataFrame,
    model_syntax: str,
    estimator: Literal["ML", "MLM", "MLMV", "MLMVS", "WLS", "WLSM", "WLSMV", "DWLS", "ULS"] = "ML",
    missing: Literal["listwise", "fiml", "direct"] = "listwise",
) -> AnalysisResult:
    """
    Exécute une Analyse Factorielle Confirmatoire (CFA) via lavaan (R).
    
    Teste un modèle de mesure théorique avec variables latentes.
    
    Args:
        df: DataFrame contenant les variables observées.
        model_syntax: Syntaxe lavaan du modèle (ex: 'f1 =~ x1 + x2 + x3').
        estimator: Estimateur ("ML", "MLM", "MLMV", "WLS", "WLSMV", etc.).
        missing: Gestion des manquantes ("listwise", "fiml", "direct").
    
    Returns:
        AnalysisResult avec charges, ajustement, indices de fit.
    """
    from app.r_bridge.bridge import call_r_script
    
    if df is None:
        raise ValueError("DataFrame requis.")
    if not model_syntax or not model_syntax.strip():
        raise ValueError("La syntaxe du modèle ne peut pas être vide.")
    
    # Vérifier que les variables du modèle existent dans df
    # (validation basique - plus complète côté R)
    
    payload = {
        "data": df.to_dict(orient="list"),
        "model_syntax": model_syntax,
        "estimator": estimator,
        "missing": missing,
        "type": "cfa",
    }
    
    r_result = call_r_script("sem.R", payload)
    
    if "error" in r_result:
        raise RuntimeError(f"CFA a échoué via le pont R : {r_result['error']}")
    
    # Extraction résultats
    estimates = r_result.get("parameters", {})
    standard_errors = r_result.get("standard_errors", {})
    p_values = r_result.get("p_values", {})
    
    # Intervalles de confiance
    confidence_intervals = {}
    for term in estimates:
        if term in standard_errors and standard_errors[term] is not None:
            se = float(standard_errors[term])
            est = float(estimates[term])
            confidence_intervals[term] = (est - 1.96 * se, est + 1.96 * se)
    
    # Métriques d'ajustement
    model_metrics: dict[str, Any] = {
        "method_family": "sem",
        "model_type": "cfa",
        "estimator": estimator,
        "missing": missing,
        "chisq": float(r_result.get("chisq", 0)),
        "df": int(r_result.get("df", 0)),
        "p_value_chisq": float(r_result.get("p_value_chisq", 1)),
        "cfi": float(r_result.get("cfi", 0)) if r_result.get("cfi") else None,
        "tli": float(r_result.get("tli", 0)) if r_result.get("tli") else None,
        "rmsea": float(r_result.get("rmsea", 0)) if r_result.get("rmsea") else None,
        "rmsea_ci_lower": float(r_result.get("rmsea_ci_lower", 0)) if r_result.get("rmsea_ci_lower") else None,
        "rmsea_ci_upper": float(r_result.get("rmsea_ci_upper", 0)) if r_result.get("rmsea_ci_upper") else None,
        "srmr": float(r_result.get("srmr", 0)) if r_result.get("srmr") else None,
        "aic": float(r_result.get("aic", 0)) if r_result.get("aic") else None,
        "bic": float(r_result.get("bic", 0)) if r_result.get("bic") else None,
        "n_obs": int(r_result.get("n_obs", len(df))),
        "n_params": int(r_result.get("n_params", 0)),
        "tables": {
            "parameters": [
                {
                    "lhs": lhs,
                    "op": op,
                    "rhs": rhs,
                    "est": float(est),
                    "se": float(se) if se else None,
                    "z": float(z) if z else None,
                    "pvalue": float(p) if p else None,
                    "ci_lower": float(ci_lower) if ci_lower else None,
                    "ci_upper": float(ci_upper) if ci_upper else None,
                }
                for lhs, op, rhs, est, se, z, p, ci_lower, ci_upper in zip(
                    r_result.get("lhs", []),
                    r_result.get("op", []),
                    r_result.get("rhs", []),
                    r_result.get("est", []),
                    r_result.get("se", []),
                    r_result.get("z", []),
                    r_result.get("pvalue", []),
                    r_result.get("ci_lower", []),
                    r_result.get("ci_upper", []),
                )
            ],
        }
    }
    
    warnings = []
    if r_result.get("warning"):
        warnings.append(r_result["warning"])
    if not r_result.get("converged", True):
        warnings.append("Le modèle n'a pas convergé. Résultats potentiellement non fiables.")
    
    # Vérification indices d'ajustement
    cfi = model_metrics.get("cfi")
    rmsea = model_metrics.get("rmsea")
    if cfi is not None and cfi < 0.90:
        warnings.append(f"CFI faible ({cfi:.3f} < 0.90) : ajustement potentiellement insuffisant.")
    if rmsea is not None and rmsea > 0.08:
        warnings.append(f"RMSEA élevé ({rmsea:.3f} > 0.08) : ajustement potentiellement insuffisant.")
    
    generated_code = _generate_cfa_code("df", model_syntax, estimator, missing)
    
    return AnalysisResult(
        method=CFA_SPEC.method_id,
        dataset_id="in_memory",
        variables={col: {"role": "observed"} for col in df.columns},
        sample_size=model_metrics["n_obs"],
        preprocessing=[f"Estimateur: {estimator}", f"Missing: {missing}"],
        estimates=estimates,
        standard_errors=standard_errors,
        confidence_intervals=confidence_intervals,
        p_values=p_values,
        model_metrics=model_metrics,
        diagnostics=[],
        warnings=warnings,
        assumptions_checked=CFA_SPEC.assumptions,
        generated_code=generated_code,
        execution_log=["CFA ajusté via lavaan (R)"],
        software_versions={
            "python": platform.python_version(),
            "R": "utilisé via r_bridge (lavaan)",
        },
    )


# ============================================================================
# 2. SEM (Modèles d'Équations Structurelles)
# ============================================================================

SEM_SPEC = MethodSpec(
    method_id="sem",
    label_fr="Modèle d'Équations Structurelles (SEM)",
    family="multivariate",
    engine="r",
    outcome_types=["continuous"],
    predictor_types=[],
    min_sample_size=150,
    assumptions=[
        "Variables continues",
        "Distribution normale multivariée",
        "Modèle correctement spécifié (identifié)",
        "Taille d'échantillon suffisante",
    ],
    reference_impl="lavaan::sem",
    r_reference="lavaan::sem",
    phase=20,
    extra=None,
    default_params={"estimator": "ML", "missing": "listwise"},
)


def _generate_sem_code(
    df_var: str,
    model_syntax: str,
    estimator: str,
    missing: str,
) -> str:
    return f"""import pandas as pd
# Ce modèle utilise le pont R (lavaan) pour SEM
# df = pd.read_csv("donnees.csv")
df = {df_var}

# La syntaxe lavaan est fournie par l'utilisateur
model_syntax = \"\"\"{model_syntax}\"\"\"

# L'exécution réelle est déléguée à R via le pont.
"""


def run_sem(
    df: pd.DataFrame,
    model_syntax: str,
    estimator: Literal["ML", "MLM", "MLMV", "MLMVS", "WLS", "WLSM", "WLSMV", "DWLS", "ULS"] = "ML",
    missing: Literal["listwise", "fiml", "direct"] = "listwise",
) -> AnalysisResult:
    """
    Exécute un Modèle d'Équations Structurelles (SEM) via lavaan (R).
    
    Teste un modèle structurel avec relations causales entre variables latentes.
    
    Args:
        df: DataFrame contenant les variables observées.
        model_syntax: Syntaxe lavaan complète (mesure + structure).
        estimator: Estimateur.
        missing: Gestion des manquantes.
    
    Returns:
        AnalysisResult avec coefficients, indices d'ajustement, effets directs/indirects.
    """
    from app.r_bridge.bridge import call_r_script
    
    if df is None:
        raise ValueError("DataFrame requis.")
    if not model_syntax or not model_syntax.strip():
        raise ValueError("La syntaxe du modèle ne peut pas être vide.")
    
    payload = {
        "data": df.to_dict(orient="list"),
        "model_syntax": model_syntax,
        "estimator": estimator,
        "missing": missing,
        "type": "sem",
    }
    
    r_result = call_r_script("sem.R", payload)
    
    if "error" in r_result:
        raise RuntimeError(f"SEM a échoué via le pont R : {r_result['error']}")
    
    estimates = r_result.get("parameters", {})
    standard_errors = r_result.get("standard_errors", {})
    p_values = r_result.get("p_values", {})
    
    confidence_intervals = {}
    for term in estimates:
        if term in standard_errors and standard_errors[term] is not None:
            se = float(standard_errors[term])
            est = float(estimates[term])
            confidence_intervals[term] = (est - 1.96 * se, est + 1.96 * se)
    
    model_metrics: dict[str, Any] = {
        "method_family": "sem",
        "model_type": "sem",
        "estimator": estimator,
        "missing": missing,
        "chisq": float(r_result.get("chisq", 0)),
        "df": int(r_result.get("df", 0)),
        "p_value_chisq": float(r_result.get("p_value_chisq", 1)),
        "cfi": float(r_result.get("cfi", 0)) if r_result.get("cfi") else None,
        "tli": float(r_result.get("tli", 0)) if r_result.get("tli") else None,
        "rmsea": float(r_result.get("rmsea", 0)) if r_result.get("rmsea") else None,
        "rmsea_ci_lower": float(r_result.get("rmsea_ci_lower", 0)) if r_result.get("rmsea_ci_lower") else None,
        "rmsea_ci_upper": float(r_result.get("rmsea_ci_upper", 0)) if r_result.get("rmsea_ci_upper") else None,
        "srmr": float(r_result.get("srmr", 0)) if r_result.get("srmr") else None,
        "aic": float(r_result.get("aic", 0)) if r_result.get("aic") else None,
        "bic": float(r_result.get("bic", 0)) if r_result.get("bic") else None,
        "n_obs": int(r_result.get("n_obs", len(df))),
        "n_params": int(r_result.get("n_params", 0)),
        "tables": {
            "parameters": [
                {
                    "lhs": lhs,
                    "op": op,
                    "rhs": rhs,
                    "est": float(est),
                    "se": float(se) if se else None,
                    "z": float(z) if z else None,
                    "pvalue": float(p) if p else None,
                    "ci_lower": float(ci_lower) if ci_lower else None,
                    "ci_upper": float(ci_upper) if ci_upper else None,
                }
                for lhs, op, rhs, est, se, z, p, ci_lower, ci_upper in zip(
                    r_result.get("lhs", []),
                    r_result.get("op", []),
                    r_result.get("rhs", []),
                    r_result.get("est", []),
                    r_result.get("se", []),
                    r_result.get("z", []),
                    r_result.get("pvalue", []),
                    r_result.get("ci_lower", []),
                    r_result.get("ci_upper", []),
                )
            ],
            "indirect_effects": [
                {
                    "label": label,
                    "est": float(est),
                    "se": float(se) if se else None,
                    "z": float(z) if z else None,
                    "pvalue": float(p) if p else None,
                    "ci_lower": float(ci_lower) if ci_lower else None,
                    "ci_upper": float(ci_upper) if ci_upper else None,
                }
                for label, est, se, z, p, ci_lower, ci_upper in zip(
                    r_result.get("indirect_label", []),
                    r_result.get("indirect_est", []),
                    r_result.get("indirect_se", []),
                    r_result.get("indirect_z", []),
                    r_result.get("indirect_pvalue", []),
                    r_result.get("indirect_ci_lower", []),
                    r_result.get("indirect_ci_upper", []),
                )
            ] if "indirect_label" in r_result else [],
        }
    }
    
    warnings = []
    if r_result.get("warning"):
        warnings.append(r_result["warning"])
    if not r_result.get("converged", True):
        warnings.append("Le modèle n'a pas convergé. Résultats potentiellement non fiables.")
    
    cfi = model_metrics.get("cfi")
    rmsea = model_metrics.get("rmsea")
    if cfi is not None and cfi < 0.90:
        warnings.append(f"CFI faible ({cfi:.3f} < 0.90) : ajustement potentiellement insuffisant.")
    if rmsea is not None and rmsea > 0.08:
        warnings.append(f"RMSEA élevé ({rmsea:.3f} > 0.08) : ajustement potentiellement insuffisant.")
    
    generated_code = _generate_sem_code("df", model_syntax, estimator, missing)
    
    return AnalysisResult(
        method=SEM_SPEC.method_id,
        dataset_id="in_memory",
        variables={col: {"role": "observed"} for col in df.columns},
        sample_size=model_metrics["n_obs"],
        preprocessing=[f"Estimateur: {estimator}", f"Missing: {missing}"],
        estimates=estimates,
        standard_errors=standard_errors,
        confidence_intervals=confidence_intervals,
        p_values=p_values,
        model_metrics=model_metrics,
        diagnostics=[],
        warnings=warnings,
        assumptions_checked=SEM_SPEC.assumptions,
        generated_code=generated_code,
        execution_log=["SEM ajusté via lavaan (R)"],
        software_versions={
            "python": platform.python_version(),
            "R": "utilisé via r_bridge (lavaan)",
        },
    )


# Enregistrement dans le registre au chargement du module
register_method(CFA_SPEC, run_cfa)
register_method(SEM_SPEC, run_sem)