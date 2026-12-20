"""Analyse en Composantes Principales (ACP)."""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from app.results.codegen import register_codegen
from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, register_method

logger = logging.getLogger(__name__)

PCA_SPEC = MethodSpec(
    method_id="pca",
    label_fr="Analyse en Composantes Principales (ACP)",
    family="multivariate",
    engine="python",
    outcome_types=["continuous"],
    predictor_types=[],
    min_sample_size=3,
    assumptions=[
        "Linéarité des relations entre variables",
        "Absence de valeurs aberrantes extrêmes",
        "Variables continues (ou ordinales traitées comme continues)"
    ],
    reference_impl="sklearn.decomposition.PCA",
    r_reference="stats::prcomp",
    phase=20,
    extra="multivariate",
    default_params={"n_components": None, "standardize": True},
)


def _generate_pca_code(params: dict[str, Any]) -> str:
    """Génère le code Python reproductible pour l'ACP."""
    df_var = str(params.get("df_var", "df"))
    variables = list(params["variables"])
    n_components = params.get("n_components")
    standardize = bool(params.get("standardize", True))
    n_comp_str = "None" if n_components is None else str(n_components)
    return f"""import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# 1. Chargement des données (à adapter selon la source réelle)
# df = pd.read_csv("donnees.csv")
df = {df_var}  # Remplacer par le chargement réel
variables = {variables!r}

# 2. Préparation des données
X = df[variables].dropna()

# 3. Standardisation
if {standardize}:
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
else:
    X_scaled = X.values

# 4. Calcul de l'ACP
pca = PCA(n_components={n_comp_str})
pca.fit(X_scaled)

# 5. Extraction des résultats
explained_variance = pca.explained_variance_ratio_ * 100
cumulative_variance = np.cumsum(explained_variance)
loadings = pd.DataFrame(
    pca.components_.T, 
    index=variables, 
    columns=[f"PC{{i+1}}" for i in range(pca.n_components_)]
)
scores = pd.DataFrame(
    pca.transform(X_scaled), 
    index=X.index, 
    columns=[f"PC{{i+1}}" for i in range(pca.n_components_)]
)

print("Variance expliquée (%) :\\n", explained_variance)
print("\\nCharges factorielles (Loadings) :\\n", loadings)
"""


def run_pca(
    df: pd.DataFrame,
    variables: list[str],
    n_components: int | None = None,
    standardize: bool = True,
) -> AnalysisResult:
    """
    Exécute une Analyse en Composantes Principales (ACP).
    
    Si n_components est None, le nombre de composantes est choisi automatiquement
    selon le critère de Kaiser (valeur propre > 1, si standardisé) ou pour 
    expliquer au moins 80% de la variance totale.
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
    
    if n_obs_after < PCA_SPEC.min_sample_size:
        raise ValueError(f"Nombre d'observations insuffisant après suppression des NA : {n_obs_after} < {PCA_SPEC.min_sample_size}")
    
    preprocessing: list[str] = []
    if n_obs_before != n_obs_after:
        preprocessing.append(f"Suppression de {n_obs_before - n_obs_after} lignes contenant des valeurs manquantes.")
        execution_log.append(preprocessing[0])

    # 2. Standardisation
    if standardize:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        execution_log.append("Les variables ont été standardisées (moyenne=0, écart-type=1).")
    else:
        X_scaled = X.values
        execution_log.append("Les variables n'ont pas été standardisées (ACP sur matrice de covariance).")

    # 3. Détermination automatique du nombre de composantes si None
    pca_full = PCA()
    pca_full.fit(X_scaled)
    explained_variance_ratio = pca_full.explained_variance_ratio_
    eigenvalues = pca_full.explained_variance_
    
    if n_components is None:
        # Critère de Kaiser : valeurs propres > 1 (uniquement pertinent si standardisé)
        kaiser_components = int(np.sum(eigenvalues > 1.0)) if standardize else 0
        # Critère des 80% de variance cumulée
        cum_var = np.cumsum(explained_variance_ratio)
        var80_components = int(np.argmax(cum_var >= 0.80) + 1)
        
        # On prend le max des deux pour être conservateur, avec un minimum de 2 et un max de len(variables)
        auto_n_components = max(kaiser_components, var80_components, 2)
        n_components = min(auto_n_components, len(variables))
        execution_log.append(
            f"Nombre de composantes choisi automatiquement : {n_components} "
            f"(Kaiser: {kaiser_components}, 80% variance: {var80_components})."
        )
    else:
        execution_log.append(f"Nombre de composantes fixé par l'utilisateur : {n_components}.")

    # 4. Calcul de l'ACP finale
    pca = PCA(n_components=n_components)
    pca.fit(X_scaled)
    
    # 5. Construction des tableaux de résultats
    comp_names = [f"PC{i+1}" for i in range(n_components)]
    
    loadings_df = pd.DataFrame(
        pca.components_.T,
        index=variables,
        columns=comp_names
    )
    
    scores_df = pd.DataFrame(
        pca.transform(X_scaled),
        index=X.index,
        columns=comp_names
    )
    
    explained_var_df = pd.DataFrame({
        "Composante": comp_names,
        "Variance expliquée (%)": pca.explained_variance_ratio_ * 100,
        "Variance cumulée (%)": np.cumsum(pca.explained_variance_ratio_) * 100
    })
    
    # 6. Assemblage du résultat
    model_metrics: dict[str, Any] = {
        "method_family": PCA_SPEC.family,
        "n_obs_used": n_obs_after,
        "n_obs_dropped": n_obs_before - n_obs_after,
        "n_components": n_components,
        "standardized": standardize,
        "tables": {
            "explained_variance": explained_var_df.to_dict(orient="records"),
            "loadings": loadings_df.reset_index().to_dict(orient="records"),
            "scores": scores_df.reset_index().to_dict(orient="records"),
        }
    }
    
    generated_code = _generate_pca_code(
        {
            "variables": variables,
            "n_components": n_components,
            "standardize": standardize,
        }
    )
    
    return AnalysisResult(
        method=PCA_SPEC.method_id,
        dataset_id="",  # À remplir par l'appelant
        variables={"variables": variables},
        sample_size=n_obs_after,
        preprocessing=preprocessing,
        estimates={},  # Pas de coefficients pour l'ACP
        standard_errors={},
        confidence_intervals={},
        p_values={},  # Pas de p-values pour l'ACP
        model_metrics=model_metrics,
        diagnostics=[],
        warnings=warnings,
        assumptions_checked=PCA_SPEC.assumptions,
        generated_code=generated_code,
        execution_log=execution_log,
        software_versions={"sklearn": "installed"},
    )

# Enregistrement dans le registre au chargement du module
register_method(PCA_SPEC, run_pca)
register_codegen(PCA_SPEC.method_id, _generate_pca_code)