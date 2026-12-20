"""Analyse Factorielle Exploratoire (AFE) V2.
Implémente : EFA avec KMO, test de Bartlett, rotations.
"""
from __future__ import annotations

import logging
import platform
from typing import Any, Literal

import numpy as np
import pandas as pd
from factor_analyzer import FactorAnalyzer, calculate_bartlett_sphericity, calculate_kmo

from app.diagnostics.checks_multivariate import run_all_efa_diagnostics
from app.results.codegen import register_codegen
from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, register_method

logger = logging.getLogger(__name__)

EFA_SPEC = MethodSpec(
    method_id="efa",
    label_fr="Analyse Factorielle Exploratoire (AFE)",
    family="multivariate",
    engine="python",
    outcome_types=["continuous"],
    predictor_types=[],
    min_sample_size=50,
    assumptions=[
        "Linéarité des relations entre variables",
        "Absence de multicolinéarité parfaite",
        "Variables continues",
        "Matrice de corrélation factorisable (KMO > 0.6, Bartlett significatif)",
    ],
    reference_impl="factor_analyzer.FactorAnalyzer",
    r_reference="psych::fa",
    phase=20,
    extra="multivariate",
    default_params={"n_factors": None, "rotation": "varimax", "method": "ml"},
)


def _generate_efa_code(params: dict[str, Any]) -> str:
    """Génère le code Python reproductible pour l'AFE."""
    df_var = str(params.get("df_var", "df"))
    variables = list(params["variables"])
    n_factors = params.get("n_factors")
    rotation = params.get("rotation", "varimax")
    method = str(params.get("method", "ml"))
    n_factors_str = "None" if n_factors is None else str(n_factors)
    return f"""import pandas as pd
import numpy as np
from factor_analyzer import FactorAnalyzer, calculate_kmo, calculate_bartlett_sphericity

# 1. Chargement des données
# df = pd.read_csv("donnees.csv")
df = {df_var}
variables = {variables!r}

# 2. Préparation des données
X = df[variables].dropna()

# 3. Tests de factorisabilité
kmo_all, kmo_model = calculate_kmo(X)
chi2, p_value = calculate_bartlett_sphericity(X)
print(f"KMO global: {{kmo_model:.4f}}")
print(f"Test de Bartlett: chi2={{chi2:.2f}}, p={{p_value:.4f}}")

# 4. Standardisation
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 5. Calcul de l'AFE
fa = FactorAnalyzer(
    n_factors={n_factors_str},
    rotation="{rotation}",
    method="{method}",
)
fa.fit(X_scaled)

# 6. Extraction des résultats
loadings = pd.DataFrame(
    fa.loadings_,
    index=variables,
    columns=[f"Factor{{i+1}}" for i in range(fa.n_factors)],
)
eigenvalues, _ = fa.get_eigenvalues()
variance_explained = eigenvalues / len(variables) * 100
cumulative_variance = np.cumsum(variance_explained)

print("\\nValeurs propres :", eigenvalues)
print("\\nVariance expliquée (%):", variance_explained)
print("\\nCharges factorielles (Loadings) :")
print(loadings)
print("\\nCommunalités :", fa.get_communalities())
"""


def run_efa(
    df: pd.DataFrame,
    variables: list[str],
    n_factors: int | None = None,
    rotation: Literal["varimax", "promax", "oblimin", "quartimax", "equamax", None] = "varimax",
    method: Literal["ml", "principal", "uls", "gls", "wls"] = "ml",
) -> AnalysisResult:
    from factor_analyzer import FactorAnalyzer, calculate_bartlett_sphericity, calculate_kmo
    """
    Exécute une Analyse Factorielle Exploratoire (AFE).
    
    Inclut KMO (Kaiser-Meyer-Olkin) et test de sphéricité de Bartlett
    pour évaluer la factorisabilité des données.
    
    Args:
        df: DataFrame contenant les données.
        variables: Liste des noms des variables à analyser.
        n_factors: Nombre de facteurs à extraire (None = critères de Kaiser + variance).
        rotation: Type de rotation ("varimax", "promax", "oblimin", "quartimax", "equamax", None).
        method: Méthode d'extraction ("ml", "principal", "uls", "gls", "wls").
    
    Returns:
        AnalysisResult avec charges, valeurs propres, KMO, Bartlett, communalités.
    """
    execution_log: list[str] = []
    warnings: list[str] = []
    
    # 1. Validation des entrées
    if not variables:
        raise ValueError("La liste des variables ne peut pas être vide.")
    missing_vars = [v for v in variables if v not in df.columns]
    if missing_vars:
        raise ValueError(f"Variables manquantes dans le DataFrame : {missing_vars}")
    
    X_raw = df[variables]
    n_obs_before = len(X_raw)
    X = X_raw.dropna()
    n_obs_after = len(X)
    
    if n_obs_after < EFA_SPEC.min_sample_size:
        raise ValueError(
            f"Nombre d'observations insuffisant après suppression des NA : "
            f"{n_obs_after} < {EFA_SPEC.min_sample_size}"
        )
    
    preprocessing: list[str] = []
    if n_obs_before != n_obs_after:
        preprocessing.append(f"Suppression de {n_obs_before - n_obs_after} lignes contenant des valeurs manquantes.")
        execution_log.append(preprocessing[0])
    
    # 2. Tests de factorisabilité
    # KMO
    kmo_all, kmo_model = calculate_kmo(X)
    kmo_values = {}
    for i, var in enumerate(variables):
        kmo_values[var] = float(kmo_all[i])
    
    execution_log.append(f"KMO global : {kmo_model:.4f}")
    if kmo_model < 0.6:
        warnings.append(
            f"KMO global faible ({kmo_model:.3f} < 0.6) : "
            "les données peuvent ne pas être adaptées à l'analyse factorielle."
        )
    
    # Test de Bartlett
    chi2_bartlett, p_bartlett = calculate_bartlett_sphericity(X)
    execution_log.append(f"Test de Bartlett : chi2 = {chi2_bartlett:.2f}, p = {p_bartlett:.6f}")
    if p_bartlett >= 0.05:
        warnings.append(
            "Test de Bartlett non significatif (p >= 0.05) : "
            "la matrice de corrélation pourrait être une matrice identité."
        )
    
    # 3. Détermination automatique du nombre de facteurs si None
    if n_factors is None:
        # Critère de Kaiser : valeurs propres > 1 (sur matrice de corrélation)
        # Utiliser la matrice de corrélation pour les valeurs propres
        corr_matrix = X.corr()
        eigvals, _ = np.linalg.eigh(corr_matrix)
        eigenvalues = np.sort(eigvals)[::-1]  # Tri décroissant
        kaiser_factors = int(np.sum(eigenvalues > 1.0))
        
        # Critère de variance cumulée > 80%
        var_explained = eigenvalues / np.sum(eigenvalues) * 100
        cum_var = np.cumsum(var_explained)
        var80_factors = int(np.argmax(cum_var >= 80.0) + 1)
        
        n_factors = max(kaiser_factors, var80_factors, 1)
        # ML nécessite n_factors < n_variables
        n_factors = min(n_factors, len(variables) - 1)
        execution_log.append(
            f"Nombre de facteurs choisi automatiquement : {n_factors} "
            f"(Kaiser: {kaiser_factors}, 80% variance: {var80_factors})."
        )
    else:
        # Vérifier que n_factors est valide pour la méthode ML
        if method == "ml" and n_factors >= len(variables):
            n_factors = len(variables) - 1
            execution_log.append(
                f"n_factors réduit à {n_factors} (requis par méthode ML)."
            )
        execution_log.append(f"Nombre de facteurs fixé par l'utilisateur : {n_factors}.")
    
    # 4. Calcul de l'AFE finale
    fa = FactorAnalyzer(
        n_factors=n_factors,
        rotation=rotation,
        method=method,
    )
    fa.fit(X)
    
    # 5. Extraction des résultats
    # Charges factorielles
    loadings_df = pd.DataFrame(
        fa.loadings_,
        index=variables,
        columns=[f"Factor{i+1}" for i in range(n_factors)]
    )
    
    # Valeurs propres et variance expliquée
    eigenvalues, _ = fa.get_eigenvalues()
    variance_explained = eigenvalues[:n_factors] / np.sum(eigenvalues) * 100
    cumulative_variance = np.cumsum(variance_explained)
    
    explained_var_df = pd.DataFrame({
        "Facteur": [f"Factor{i+1}" for i in range(n_factors)],
        "Valeur propre": eigenvalues[:n_factors],
        "Variance expliquée (%)": variance_explained,
        "Variance cumulée (%)": cumulative_variance,
    })
    
    # Communalités
    communalities = fa.get_communalities()
    communalities_df = pd.DataFrame({
        "Variable": variables,
        "Communalité": communalities,
    })
    
    # Scores factoriels
    scores = fa.transform(X)
    scores_df = pd.DataFrame(
        scores,
        index=X.index,
        columns=[f"Factor{i+1}" for i in range(n_factors)]
    )
    
    # 6. Assemblage du résultat
    model_metrics: dict[str, Any] = {
        "method_family": EFA_SPEC.family,
        "n_obs_used": n_obs_after,
        "n_obs_dropped": n_obs_before - n_obs_after,
        "n_factors": n_factors,
        "rotation": rotation if rotation else "none",
        "extraction_method": method,
        "kmo_global": float(kmo_model),
        "kmo_per_variable": kmo_values,
        "bartlett_chi2": float(chi2_bartlett),
        "bartlett_p_value": float(p_bartlett),
        "tables": {
            "explained_variance": explained_var_df.to_dict(orient="records"),
            "loadings": loadings_df.reset_index().to_dict(orient="records"),
            "scores": scores_df.reset_index().to_dict(orient="records"),
            "communalities": communalities_df.to_dict(orient="records"),
        }
    }
    
    generated_code = _generate_efa_code(
        {
            "variables": variables,
            "n_factors": n_factors,
            "rotation": rotation,
            "method": method,
        }
    )
    
    # Diagnostics multivariés (T20.9)
    diagnostics = run_all_efa_diagnostics(
        kmo_model=kmo_model,
        kmo_per_var=kmo_values,
        bartlett_p=p_bartlett,
        loadings=fa.loadings_,
        communalities=communalities,
    )
    
    return AnalysisResult(
        method=EFA_SPEC.method_id,
        dataset_id="",
        variables={"variables": variables},
        sample_size=n_obs_after,
        preprocessing=preprocessing,
        estimates={},  # Pas de coefficients pour l'AFE
        standard_errors={},
        confidence_intervals={},
        p_values={},
        model_metrics=model_metrics,
        diagnostics=diagnostics,
        warnings=warnings,
        assumptions_checked=EFA_SPEC.assumptions,
        generated_code=generated_code,
        execution_log=execution_log,
        software_versions={"factor_analyzer": "installed"},
    )


# Enregistrement dans le registre au chargement du module
register_method(EFA_SPEC, run_efa)
register_codegen(EFA_SPEC.method_id, _generate_efa_code)