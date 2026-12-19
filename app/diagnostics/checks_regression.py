"""Diagnostics de régression V2.
Implémente les vérifications d'hypothèses pour les modèles de régression.
"""
from __future__ import annotations

import platform
from dataclasses import dataclass, field
from typing import Any, Literal

import matplotlib
matplotlib.use('Agg')  # Backend non-interactif
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import scipy.stats as stats
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan, het_white
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson

from app.diagnostics.models import DiagnosticFinding, Severity
from app.results.models import AnalysisResult


# ============================================================================
# 5 fonctions DiagnosticFinding individuelles (V2 §7.6, T18.5)
# ============================================================================


def check_heteroscedasticity(result, residuals: np.ndarray | None = None) -> list[DiagnosticFinding]:
    """Vérifie l'homoscédasticité des résidus (Breusch-Pagan, White).
    
    Args:
        result: Objet résultat statsmodels (OLS, GLM, RLM, Logit, Probit, etc.).
        residuals: Résidus du modèle (optionnel, extrait de result si non fourni).
    
    Returns:
        Liste de DiagnosticFinding (code: HETEROSCEDASTICITY).
    
    Seuils et sources :
    - Breusch-Pagan p < 0.05 → PROBABLE_ISSUE (source: Greene, 2003)
    - White p < 0.05 → PROBABLE_ISSUE (robuste aux non-normalités)
    """
    findings: list[DiagnosticFinding] = []
    
    # Extraire les résidus de manière robuste selon le type de modèle
    if residuals is None:
        # Essayer différents attributs selon le type de modèle
        if hasattr(result, 'resid'):
            residuals = result.resid
        elif hasattr(result, 'resid_pearson'):
            residuals = result.resid_pearson
        elif hasattr(result, 'resid_deviance'):
            residuals = result.resid_deviance
        elif hasattr(result, 'resid_response'):
            residuals = result.resid_response
        elif hasattr(result, 'resid_working'):
            residuals = result.resid_working
        else:
            # Dernier recours : résidus de réponse
            try:
                residuals = result.model.endog - result.fittedvalues
            except Exception:
                residuals = np.array([])
    
    if len(residuals) == 0:
        return findings
    
    # Extraire exog de manière robuste
    exog = None
    if hasattr(result, 'model') and hasattr(result.model, 'exog'):
        exog = result.model.exog
    elif hasattr(result, 'model') and hasattr(result.model, 'data') and hasattr(result.model.data, 'orig_exog'):
        exog = result.model.data.orig_exog
    
    if exog is None:
        return findings
    
    try:
        bp_stat, bp_p, _, _ = het_breuschpagan(residuals, exog)
        if bp_p < 0.05:
            findings.append(
                DiagnosticFinding(
                    code="HETEROSCEDASTICITY",
                    severity=Severity.PROBABLE_ISSUE,
                    message=(
                        f"Hétéroscédasticité détectée (Breusch-Pagan: stat={bp_stat:.4f}, p={bp_p:.4f}). "
                        "Les erreurs standards peuvent être biaisées. "
                        "Envisagez des erreurs standards robustes (HC3) ou une transformation de la variable cible."
                    ),
                    details={
                        "test": "breusch_pagan",
                        "statistic": float(bp_stat),
                        "p_value": float(bp_p),
                    },
                )
            )
    except Exception:
        pass
    
    try:
        white_stat, white_p, _, _ = het_white(residuals, exog)
        if white_p < 0.05:
            findings.append(
                DiagnosticFinding(
                    code="HETEROSCEDASTICITY",
                    severity=Severity.PROBABLE_ISSUE,
                    message=(
                        f"Hétéroscédasticité détectée (Test de White: stat={white_stat:.4f}, p={white_p:.4f}). "
                        "Le test de White est robuste à la non-normalité des résidus."
                    ),
                    details={
                        "test": "white",
                        "statistic": float(white_stat),
                        "p_value": float(white_p),
                    },
                )
            )
    except Exception:
        pass
    
    return findings


def check_residual_normality(result, residuals: np.ndarray | None = None) -> list[DiagnosticFinding]:
    """Vérifie la normalité des résidus (Shapiro-Wilk, Jarque-Bera).
    
    Args:
        result: Objet résultat statsmodels.
        residuals: Résidus du modèle (optionnel).
    
    Returns:
        Liste de DiagnosticFinding (code: NON_NORMAL_DISTRIBUTION).
    
    Seuils et sources :
    - Shapiro-Wilk p < 0.05 → WARNING (valide pour n < 5000, source: Shapiro & Wilk, 1965)
    - Jarque-Bera p < 0.05 → WARNING (test asymptotique, source: Jarque & Bera, 1987)
    - Pour n > 5000, Shapiro-Wilk devient hypersensible → avertissement seulement
    """
    findings: list[DiagnosticFinding] = []
    
    # Extraire les résidus de manière robuste
    if residuals is None:
        if hasattr(result, 'resid'):
            residuals = result.resid
        elif hasattr(result, 'resid_pearson'):
            residuals = result.resid_pearson
        elif hasattr(result, 'resid_deviance'):
            residuals = result.resid_deviance
        elif hasattr(result, 'resid_response'):
            residuals = result.resid_response
        elif hasattr(result, 'resid_working'):
            residuals = result.resid_working
        else:
            try:
                residuals = result.model.endog - result.fittedvalues
            except Exception:
                residuals = np.array([])
    
    if len(residuals) == 0:
        return findings
    
    n = len(residuals)
    
    # Shapiro-Wilk (valide pour n < 5000)
    if n < 5000:
        try:
            shapiro_stat, shapiro_p = stats.shapiro(residuals)
            if shapiro_p < 0.05:
                findings.append(
                    DiagnosticFinding(
                        code="NON_NORMAL_DISTRIBUTION",
                        severity=Severity.WARNING,
                        message=(
                            f"Les résidus ne suivent pas une distribution normale "
                            f"(Shapiro-Wilk: stat={shapiro_stat:.4f}, p={shapiro_p:.4f}). "
                            "Les intervalles de confiance et tests d'hypothèse peuvent être approximatifs."
                        ),
                        details={
                            "test": "shapiro_wilk",
                            "statistic": float(shapiro_stat),
                            "p_value": float(shapiro_p),
                            "n_obs": n,
                        },
                    )
                )
        except Exception:
            pass
    
    # Jarque-Bera (test asymptotique, valide pour grands échantillons)
    try:
        jb_result = stats.jarque_bera(residuals)
        jb_stat = float(jb_result[0]) if hasattr(jb_result, '__getitem__') else float(jb_result.statistic)
        jb_p = float(jb_result[1]) if hasattr(jb_result, '__getitem__') else float(jb_result.pvalue)
        if jb_p < 0.05:
            findings.append(
                DiagnosticFinding(
                    code="NON_NORMAL_DISTRIBUTION",
                    severity=Severity.WARNING,
                    message=(
                        f"Les résidus ne suivent pas une distribution normale "
                        f"(Jarque-Bera: stat={jb_stat:.4f}, p={jb_p:.4f}). "
                        "L'asymétrie et/ou le kurtosis excédentaire des résidus "
                        "peuvent affecter l'inférence dans les petits échantillons."
                    ),
                    details={
                        "test": "jarque_bera",
                        "statistic": float(jb_stat),
                        "p_value": float(jb_p),
                        "n_obs": n,
                    },
                )
            )
    except Exception:
        pass
    
    # Avertissement pour grands échantillons (Shapiro-Wilk hypersensible)
    if n > 5000:
        findings.append(
            DiagnosticFinding(
                code="NON_NORMAL_DISTRIBUTION",
                severity=Severity.INFORMATION,
                message=(
                    f"Échantillon important (n={n}) : le test de Shapiro-Wilk "
                    "devient hypersensible aux écarts minimes de normalité. "
                    "Privilégiez le test de Jarque-Bera ou l'inspection graphique (Q-Q plot)."
                ),
                details={"n_obs": n, "note": "shapiro_wilk_skipped_for_large_n"},
            )
        )
    
    return findings


def check_autocorrelation(result, residuals: np.ndarray | None = None) -> list[DiagnosticFinding]:
    """Vérifie l'autocorrélation des résidus (Durbin-Watson).
    
    Args:
        result: Objet résultat statsmodels.
        residuals: Résidus du modèle (optionnel).
    
    Returns:
        Liste de DiagnosticFinding (code: AUTOCORRELATED_RESIDUALS).
    
    Seuils et sources :
    - Durbin-Watson < 1.5 → autocorrélation positive probable (PROBABLE_ISSUE)
    - Durbin-Watson > 2.5 → autocorrélation négative probable (PROBABLE_ISSUE)
    - Règle empirique : 1.5 < DW < 2.5 = pas d'autocorrélation significative
    - Source : Durbin & Watson (1950), Savin & White (1977) tables critiques
    """
    findings: list[DiagnosticFinding] = []
    
    # Extraire les résidus de manière robuste
    if residuals is None:
        if hasattr(result, 'resid'):
            residuals = result.resid
        elif hasattr(result, 'resid_pearson'):
            residuals = result.resid_pearson
        elif hasattr(result, 'resid_deviance'):
            residuals = result.resid_deviance
        elif hasattr(result, 'resid_response'):
            residuals = result.resid_response
        elif hasattr(result, 'resid_working'):
            residuals = result.resid_working
        else:
            try:
                residuals = result.model.endog - result.fittedvalues
            except Exception:
                residuals = np.array([])
    
    if len(residuals) == 0:
        return findings
    
    try:
        dw_stat = durbin_watson(residuals)
        dw_stat = float(dw_stat)
        
        if dw_stat < 1.5:
            findings.append(
                DiagnosticFinding(
                    code="AUTOCORRELATED_RESIDUALS",
                    severity=Severity.PROBABLE_ISSUE,
                    message=(
                        f"Autocorrélation positive des résidus détectée "
                        f"(Durbin-Watson = {dw_stat:.3f} < 1.5). "
                        "Les erreurs standards sont sous-estimées, "
                        "les tests t et F sont invalides. "
                        "Envisagez un modèle avec corrélation sérielle (ex: AR(1)) ou des erreurs standards HAC."
                    ),
                    details={
                        "test": "durbin_watson",
                        "statistic": dw_stat,
                        "direction": "positive",
                        "threshold_low": 1.5,
                        "threshold_high": 2.5,
                    },
                )
            )
        elif dw_stat > 2.5:
            findings.append(
                DiagnosticFinding(
                    code="AUTOCORRELATED_RESIDUALS",
                    severity=Severity.PROBABLE_ISSUE,
                    message=(
                        f"Autocorrélation négative des résidus détectée "
                        f"(Durbin-Watson = {dw_stat:.3f} > 2.5). "
                        "Les erreurs standards sont sur-estimées. "
                        "Vérifiez la spécification du modèle (sur-différenciation, variables manquantes)."
                    ),
                    details={
                        "test": "durbin_watson",
                        "statistic": dw_stat,
                        "direction": "negative",
                        "threshold_low": 1.5,
                        "threshold_high": 2.5,
                    },
                )
            )
    except Exception:
        pass
    
    return findings


def check_overdispersion(result) -> list[DiagnosticFinding]:
    """Vérifie la surdispersion pour modèles de comptage (Poisson, Binomiale négative).
    
    Args:
        result: Objet résultat statsmodels GLM (famille Poisson ou NegativeBinomial).
    
    Returns:
        Liste de DiagnosticFinding (code: OVERDISPERSION).
    
    Seuils et sources :
    - Ratio Pearson χ² / ddl > 1.5 → PROBABLE_ISSUE (source: Cameron & Trivedi, 2013)
    - Ratio > 2.0 → CERTAIN_ISSUE
    - Pour Poisson : E(Y) = Var(Y) ; surdispersion si Var(Y) > E(Y)
    """
    findings: list[DiagnosticFinding] = []
    
    # Vérifier que c'est un modèle de comptage (Poisson ou NegativeBinomial)
    family_name = getattr(result.model, 'family', None)
    if family_name is not None:
        family_name = family_name.__class__.__name__.lower()
    else:
        family_name = ""
    
    is_count_model = any(fam in family_name for fam in ["poisson", "negativebinomial", "negbin"])
    
    if not is_count_model:
        return findings
    
    # Extraire resid_pearson de manière robuste
    resid_pearson = None
    if hasattr(result, 'resid_pearson'):
        resid_pearson = result.resid_pearson
    elif hasattr(result, 'resid'):
        resid_pearson = result.resid
    
    if resid_pearson is None:
        return findings
    
    try:
        # Statistique de Pearson χ²
        pearson_chi2 = np.sum((resid_pearson) ** 2)
        df_resid = result.df_resid
        
        if df_resid > 0:
            dispersion_ratio = pearson_chi2 / df_resid
            
            if dispersion_ratio > 2.0:
                findings.append(
                    DiagnosticFinding(
                        code="OVERDISPERSION",
                        severity=Severity.CERTAIN_ISSUE,
                        message=(
                            f"Surdispersion forte détectée "
                            f"(Pearson χ²/ddl = {dispersion_ratio:.2f} > 2.0). "
                            "La variance excède largement la moyenne. "
                            "Le modèle Poisson est inapproprié. "
                            "Utilisez une régression binomiale négative ou un modèle quasi-Poisson."
                        ),
                        details={
                            "test": "pearson_dispersion",
                            "pearson_chi2": float(pearson_chi2),
                            "df_resid": int(df_resid),
                            "dispersion_ratio": float(dispersion_ratio),
                            "threshold": 2.0,
                        },
                    )
                )
            elif dispersion_ratio > 1.5:
                findings.append(
                    DiagnosticFinding(
                        code="OVERDISPERSION",
                        severity=Severity.PROBABLE_ISSUE,
                        message=(
                            f"Surdispersion modérée détectée "
                            f"(Pearson χ²/ddl = {dispersion_ratio:.2f} > 1.5). "
                            "La variance excède la moyenne. "
                            "Envisagez une régression binomiale négative ou des erreurs standards robustes."
                        ),
                        details={
                            "test": "pearson_dispersion",
                            "pearson_chi2": float(pearson_chi2),
                            "df_resid": int(df_resid),
                            "dispersion_ratio": float(dispersion_ratio),
                            "threshold": 1.5,
                        },
                    )
                )
    except Exception:
        pass
    
    return findings


def check_convergence(result) -> list[DiagnosticFinding]:
    """Vérifie la convergence de l'optimiseur.
    
    Args:
        result: Objet résultat statsmodels (tout modèle avec attribut mle_retvals ou converged).
    
    Returns:
        Liste de DiagnosticFinding (code: NONCONVERGENCE).
    
    Seuils et sources :
    - Code de convergence != 0 → CERTAIN_ISSUE (documentation statsmodels)
    - Avertissements de convergence dans mle_retvals → PROBABLE_ISSUE
    - Hessienne non définie positive → PROBABLE_ISSUE
    """
    findings: list[DiagnosticFinding] = []
    
    # Vérifier l'attribut converged (MixedLM, certains GLM)
    if hasattr(result, "converged"):
        if not result.converged:
            findings.append(
                DiagnosticFinding(
                    code="NONCONVERGENCE",
                    severity=Severity.CERTAIN_ISSUE,
                    message=(
                        "Le modèle n'a pas convergé. "
                        "Les estimations sont non fiables. "
                        "Envisagez : augmenter maxiter, changer la méthode d'optimisation, "
                        "centrer/standardiser les prédicteurs, ou simplifier le modèle."
                    ),
                    details={"converged": False},
                )
            )
    
    # Vérifier mle_retvals (GLM, Logit, MNLogit, etc.)
    if hasattr(result, "mle_retvals"):
        mle_retvals = result.mle_retvals
        if isinstance(mle_retvals, dict):
            converged = mle_retvals.get("converged", True)
            if not converged:
                findings.append(
                    DiagnosticFinding(
                        code="NONCONVERGENCE",
                        severity=Severity.CERTAIN_ISSUE,
                        message=(
                            "L'optimisation du maximum de vraisemblance n'a pas convergé. "
                            f"Code de sortie: {mle_retvals.get('converged', 'inconnu')}. "
                            "Les estimations sont non fiables."
                        ),
                        details={"mle_retvals": str(mle_retvals)[:500]},
                    )
                )
    
    # Vérifier la hessienne (si accessible)
    if hasattr(result, "hessian") and result.hessian is not None:
        try:
            eigenvals = np.linalg.eigvals(result.hessian)
            if np.any(eigenvals <= 0):
                findings.append(
                    DiagnosticFinding(
                        code="NONCONVERGENCE",
                        severity=Severity.PROBABLE_ISSUE,
                        message=(
                            "La matrice hessienne n'est pas définie positive. "
                            "Cela indique un optimum non valide ou une frontière du domaine des paramètres. "
                            "Les erreurs standards et tests sont non fiables."
                        ),
                        details={
                            "negative_eigenvalues": [float(v) for v in eigenvals if v <= 0],
                        },
                    )
                )
        except Exception:
            pass
    
    return findings


# ============================================================================
# Fonction utilitaire : exécuter tous les diagnostics de régression
# ============================================================================


def run_all_regression_diagnostics(
    result,
    residuals: np.ndarray | None = None,
) -> list[DiagnosticFinding]:
    """Exécute tous les diagnostics pertinents pour un modèle de régression.
    
    Combine :
    - check_heteroscedasticity
    - check_residual_normality
    - check_autocorrelation
    - check_overdispersion (si modèle de comptage)
    - check_convergence
    
    Args:
        result: Objet résultat statsmodels.
        residuals: Résidus du modèle (optionnel).
    
    Returns:
        Liste combinée de tous les DiagnosticFinding détectés.
    """
    findings: list[DiagnosticFinding] = []
    
    findings.extend(check_heteroscedasticity(result, residuals))
    findings.extend(check_residual_normality(result, residuals))
    findings.extend(check_autocorrelation(result, residuals))
    findings.extend(check_overdispersion(result))
    findings.extend(check_convergence(result))
    
    return findings


@dataclass
class DiagnosticReport:
    """Rapport de diagnostics pour un modèle de régression."""
    
    method: str
    dataset_id: str
    
    # Tests statistiques
    normality_tests: dict[str, dict[str, float | bool]] = field(default_factory=dict)
    homoscedasticity_tests: dict[str, dict[str, float | bool | str]] = field(default_factory=dict)
    autocorrelation_tests: dict[str, dict[str, float | bool]] = field(default_factory=dict)
    
    # Métriques
    vif: dict[str, float | str] = field(default_factory=dict)
    cooks_distance: dict[int | str, float | str] = field(default_factory=dict)
    leverage: dict[int | str, float | str] = field(default_factory=dict)
    
    # Résidus
    residuals: list[float] = field(default_factory=list)
    standardized_residuals: list[float] = field(default_factory=list)
    studentized_residuals: list[float] = field(default_factory=list)
    fitted_values: list[float] = field(default_factory=list)
    
    # Visualisations (chemins des fichiers PNG)
    plots: dict[str, str] = field(default_factory=dict)
    
    # Interprétation
    warnings: list[str] = field(default_factory=list)
    assumptions_met: dict[str, bool] = field(default_factory=dict)
    
    # Code reproductible
    generated_code: str = ""
    
    # Versions
    software_versions: dict[str, str] = field(default_factory=dict)


def run_regression_diagnostics(
    df: pd.DataFrame,
    outcome: str,
    predictors: list[str],
    model_type: Literal["ols", "glm", "robust"] = "ols",
    output_dir: str = "diagnostics_output",
) -> DiagnosticReport:
    """Exécute une batterie complète de diagnostics pour un modèle de régression.
    
    Args:
        df: DataFrame contenant les données.
        outcome: Nom de la variable cible.
        predictors: Liste des noms des variables prédictives.
        model_type: Type de modèle ("ols", "glm", "robust").
        output_dir: Répertoire pour sauvegarder les graphiques.
    
    Returns:
        DiagnosticReport avec tous les résultats.
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # Construire la formule et ajuster le modèle
    formula = f"{outcome} ~ {' + '.join(predictors)}"
    
    if model_type == "ols":
        model = sm.OLS.from_formula(formula, data=df)
        result = model.fit()
    elif model_type == "glm":
        model = sm.GLM.from_formula(formula, data=df, family=sm.families.Gaussian())
        result = model.fit()
    elif model_type == "robust":
        from statsmodels.robust.robust_linear_model import RLM
        model = RLM.from_formula(formula, data=df)
        result = model.fit()
    else:
        raise ValueError(f"Type de modèle non supporté: {model_type}")
    
    # Extraire les résidus et valeurs ajustées
    residuals = result.resid
    fitted_values = result.fittedvalues
    
    # Résidus standardisés
    standardized_residuals = (residuals - residuals.mean()) / residuals.std()
    
    # Résidus studentisés (externally studentized)
    try:
        studentized_residuals = result.get_influence().resid_studentized_external
    except Exception:
        studentized_residuals = standardized_residuals
    
    # ========================================================================
    # 1. Tests de normalité
    # ========================================================================
    normality_tests: dict[str, dict[str, float | bool]] = {}
    
    # Shapiro-Wilk (valide pour n < 5000)
    if len(residuals) < 5000:
        shapiro_stat, shapiro_p = stats.shapiro(residuals)
        normality_tests["shapiro_wilk"] = {
            "statistic": float(shapiro_stat),
            "p_value": float(shapiro_p),
            "normal": bool(shapiro_p > 0.05),
        }
    
    # Jarque-Bera
    jb_result = stats.jarque_bera(residuals)
    jb_stat = float(jb_result[0]) if hasattr(jb_result, '__getitem__') else float(jb_result.statistic)
    jb_p = float(jb_result[1]) if hasattr(jb_result, '__getitem__') else float(jb_result.pvalue)
    normality_tests["jarque_bera"] = {
        "statistic": jb_stat,
        "p_value": jb_p,
        "normal": bool(jb_p > 0.05),
    }
    
    # ========================================================================
    # 2. Tests d'homoscédasticité
    # ========================================================================
    homoscedasticity_tests: dict[str, dict[str, float | bool | str]] = {}
    
    # Breusch-Pagan
    try:
        bp_stat, bp_p, _, _ = het_breuschpagan(residuals, result.model.exog)
        homoscedasticity_tests["breusch_pagan"] = {
            "statistic": float(bp_stat),
            "p_value": float(bp_p),
            "homoscedastic": bool(bp_p > 0.05),
        }
    except Exception as e:
        homoscedasticity_tests["breusch_pagan"] = {"error": str(e)}
    
    # White test
    try:
        white_stat, white_p, _, _ = het_white(residuals, result.model.exog)
        homoscedasticity_tests["white"] = {
            "statistic": float(white_stat),
            "p_value": float(white_p),
            "homoscedastic": bool(white_p > 0.05),
        }
    except Exception as e:
        homoscedasticity_tests["white"] = {"error": str(e)}
    
    # ========================================================================
    # 3. Test d'autocorrélation
    # ========================================================================
    autocorrelation_tests: dict[str, dict[str, float | bool]] = {}
    
    # Durbin-Watson
    dw_stat = durbin_watson(residuals)
    autocorrelation_tests["durbin_watson"] = {
        "statistic": float(dw_stat),
        "no_autocorrelation": bool(1.5 < dw_stat < 2.5),  # Règle empirique
    }
    
    # ========================================================================
    # 4. Multicolinéarité (VIF)
    # ========================================================================
    vif: dict[str, float | str] = {}
    if len(predictors) > 1:
        try:
            X = result.model.exog[:, 1:]  # Exclure l'intercept
            for i, pred in enumerate(predictors):
                vif_val = variance_inflation_factor(X, i)
                vif[pred] = float(vif_val)
        except Exception as e:
            vif["error"] = str(e)
    
    # ========================================================================
    # 5. Influence (Cook's distance et leverage)
    # ========================================================================
    cooks_distance: dict[int | str, float | str] = {}
    leverage: dict[int | str, float | str] = {}
    
    try:
        influence = result.get_influence()
        cooks_d, _ = influence.cooks_distance
        leverage_vals = influence.hat_matrix_diag
        
        for i in range(len(cooks_d)):
            cooks_distance[i] = float(cooks_d[i])
            leverage[i] = float(leverage_vals[i])
    except Exception as e:
        cooks_distance["error"] = str(e)
        leverage["error"] = str(e)
    
    # ========================================================================
    # 6. Visualisations
    # ========================================================================
    plots = {}
    
    try:
        # Residuals vs Fitted
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(fitted_values, residuals, alpha=0.6)
        ax.axhline(y=0, color='r', linestyle='--')
        ax.set_xlabel('Fitted values')
        ax.set_ylabel('Residuals')
        ax.set_title('Residuals vs Fitted')
        plot_path = os.path.join(output_dir, "residuals_vs_fitted.png")
        plt.savefig(plot_path, dpi=100, bbox_inches='tight')
        plt.close()
        plots["residuals_vs_fitted"] = plot_path
        
        # QQ-plot
        fig, ax = plt.subplots(figsize=(8, 6))
        stats.probplot(standardized_residuals, dist="norm", plot=ax)
        ax.set_title('Normal Q-Q')
        plot_path = os.path.join(output_dir, "qq_plot.png")
        plt.savefig(plot_path, dpi=100, bbox_inches='tight')
        plt.close()
        plots["qq_plot"] = plot_path
        
        # Scale-Location (Spread-Location)
        fig, ax = plt.subplots(figsize=(8, 6))
        sqrt_abs_std_resid = np.sqrt(np.abs(standardized_residuals))
        ax.scatter(fitted_values, sqrt_abs_std_resid, alpha=0.6)
        ax.set_xlabel('Fitted values')
        ax.set_ylabel('√|Standardized Residuals|')
        ax.set_title('Scale-Location')
        plot_path = os.path.join(output_dir, "scale_location.png")
        plt.savefig(plot_path, dpi=100, bbox_inches='tight')
        plt.close()
        plots["scale_location"] = plot_path
        
        # Residuals vs Leverage
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(list(leverage.values()), standardized_residuals, alpha=0.6)
        ax.axhline(y=0, color='r', linestyle='--')
        ax.set_xlabel('Leverage')
        ax.set_ylabel('Standardized Residuals')
        ax.set_title('Residuals vs Leverage')
        plot_path = os.path.join(output_dir, "residuals_vs_leverage.png")
        plt.savefig(plot_path, dpi=100, bbox_inches='tight')
        plt.close()
        plots["residuals_vs_leverage"] = plot_path
        
    except Exception as e:
        plots["error"] = str(e)
    
    # ========================================================================
    # 7. Interprétation et warnings
    # ========================================================================
    warnings = []
    assumptions_met: dict[str, bool] = {}
    
    # Normalité
    if "shapiro_wilk" in normality_tests:
        assumptions_met["normality"] = bool(normality_tests["shapiro_wilk"]["normal"])
        if not assumptions_met["normality"]:
            warnings.append("Les résidus ne suivent pas une distribution normale (Shapiro-Wilk p < 0.05)")
    
    # Homoscédasticité
    if "breusch_pagan" in homoscedasticity_tests and "p_value" in homoscedasticity_tests["breusch_pagan"]:
        assumptions_met["homoscedasticity"] = bool(
            homoscedasticity_tests["breusch_pagan"]["homoscedastic"]
        )
        if not assumptions_met["homoscedasticity"]:
            warnings.append("Hétéroscédasticité détectée (Breusch-Pagan p < 0.05)")
    
    # Autocorrélation
    assumptions_met["no_autocorrelation"] = bool(
        autocorrelation_tests["durbin_watson"]["no_autocorrelation"]
    )
    if not assumptions_met["no_autocorrelation"]:
        warnings.append(f"Autocorrélation potentielle détectée (Durbin-Watson = {dw_stat:.3f})")
    
    # Multicolinéarité
    if vif and "error" not in vif:
        max_vif = max(
            value for value in vif.values() if isinstance(value, float)
        )
        assumptions_met["no_multicollinearity"] = max_vif < 5.0
        if not assumptions_met["no_multicollinearity"]:
            warnings.append(f"Multicolinéarité élevée détectée (VIF max = {max_vif:.2f})")
    
    # Points influents
    if cooks_distance and "error" not in cooks_distance:
        influential_points = [
            i
            for i, d in cooks_distance.items()
            if isinstance(i, int) and isinstance(d, float) and d > 4 / len(residuals)
        ]
        assumptions_met["no_influential_points"] = len(influential_points) == 0
        if not assumptions_met["no_influential_points"]:
            warnings.append(f"{len(influential_points)} points influents détectés (Cook's distance > 4/n)")
    
    # ========================================================================
    # 8. Code reproductible
    # ========================================================================
    generated_code = f"""import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan, het_white
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.outliers_influence import variance_inflation_factor
import scipy.stats as stats
import matplotlib.pyplot as plt

df = pd.read_csv("CHEMIN_VERS_VOS_DONNEES.csv")
formula = "{formula}"

# Ajuster le modèle
model = sm.OLS.from_formula(formula, data=df).fit()

# Résidus
residuals = model.resid
fitted = model.fittedvalues

# Tests de normalité
shapiro_stat, shapiro_p = stats.shapiro(residuals)
print(f"Shapiro-Wilk: stat={{shapiro_stat:.4f}}, p={{shapiro_p:.4f}}")

# Test d'homoscédasticité
bp_stat, bp_p, _, _ = het_breuschpagan(residuals, model.model.exog)
print(f"Breusch-Pagan: stat={{bp_stat:.4f}}, p={{bp_p:.4f}}")

# Test d'autocorrélation
dw_stat = durbin_watson(residuals)
print(f"Durbin-Watson: {{dw_stat:.4f}}")

# VIF
X = model.model.exog[:, 1:]
for i, pred in enumerate({predictors}):
    vif = variance_inflation_factor(X, i)
    print(f"VIF {{pred}}: {{vif:.2f}}")

# Cook's distance
influence = model.get_influence()
cooks_d, _ = influence.cooks_distance
print(f"Points influents (Cook's > 4/n): {{sum(cooks_d > 4/len(residuals))}}")

# Visualisations
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes[0, 0].scatter(fitted, residuals, alpha=0.6)
axes[0, 0].axhline(y=0, color='r', linestyle='--')
axes[0, 0].set_title('Residuals vs Fitted')

stats.probplot(residuals, dist="norm", plot=axes[0, 1])
axes[0, 1].set_title('Normal Q-Q')

sqrt_abs_resid = np.sqrt(np.abs(residuals))
axes[1, 0].scatter(fitted, sqrt_abs_resid, alpha=0.6)
axes[1, 0].set_title('Scale-Location')

leverage = influence.hat_matrix_diag
axes[1, 1].scatter(leverage, residuals, alpha=0.6)
axes[1, 1].axhline(y=0, color='r', linestyle='--')
axes[1, 1].set_title('Residuals vs Leverage')

plt.tight_layout()
plt.savefig("diagnostics.png", dpi=150)
plt.show()
"""
    
    return DiagnosticReport(
        method=f"{model_type}_regression_diagnostics",
        dataset_id="in_memory",
        normality_tests=normality_tests,
        homoscedasticity_tests=homoscedasticity_tests,
        autocorrelation_tests=autocorrelation_tests,
        vif=vif,
        cooks_distance=cooks_distance,
        leverage=leverage,
        residuals=residuals.tolist(),
        standardized_residuals=standardized_residuals.tolist(),
        studentized_residuals=studentized_residuals.tolist() if hasattr(studentized_residuals, '__iter__') else [],
        fitted_values=fitted_values.tolist(),
        plots=plots,
        warnings=warnings,
        assumptions_met=assumptions_met,
        generated_code=generated_code,
        software_versions={
            "python": platform.python_version(),
            "statsmodels": sm.__version__,
            "scipy": scipy.__version__,
        },
    )