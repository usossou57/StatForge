"""AFC (Analyse Factorielle des Correspondances) et ACM (Analyse des Correspondances Multiples) V2.
Implémente : AFC pour tableaux de contingence, ACM pour variables catégorielles multiples.
"""
from __future__ import annotations

import logging
import platform
from typing import Any

import numpy as np
import pandas as pd
import prince

from app.diagnostics.checks_multivariate import run_all_ca_diagnostics
from app.results.codegen import register_codegen
from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, register_method

logger = logging.getLogger(__name__)

# ============================================================================
# 1. AFC (Analyse Factorielle des Correspondances)
# ============================================================================

AFC_SPEC = MethodSpec(
    method_id="correspondence_analysis",
    label_fr="Analyse Factorielle des Correspondances (AFC)",
    family="multivariate",
    engine="python",
    outcome_types=["categorical"],
    predictor_types=["categorical"],
    min_sample_size=20,
    assumptions=[
        "Variables catégorielles",
        "Fréquences suffisantes par cellule (idéalement > 5)",
        "Independence des observations",
    ],
    reference_impl="prince.CA",
    r_reference="FactoMineR::CA",
    phase=20,
    extra="multivariate",
    default_params={},
)


def _generate_ca_code(params: dict[str, Any]) -> str:
    """Génère le code Python reproductible pour l'AFC."""
    df_var = str(params.get("df_var", "df"))
    row = str(params["row"])
    col = str(params["col"])
    return f"""import pandas as pd
import prince

# 1. Chargement des données
# df = pd.read_csv("donnees.csv")
df = {df_var}

# 2. Table de contingence
contingency = pd.crosstab(df["{row}"], df["{col}"])
print("Table de contingence :")
print(contingency)

# 3. AFC
ca = prince.CA(
    n_components=min(contingency.shape) - 1,
    n_iter=3,
    random_state=42,
)
ca = ca.fit(contingency)

# 4. Résultats
print("\\nValeurs propres (inertie) :", ca.eigenvalues_)
print("\\nInertie expliquée (%):", ca.explained_inertia_ * 100)
print("\\nCoordonnées lignes :")
print(ca.row_coordinates(contingency))
print("\\nCoordonnées colonnes :")
print(ca.column_coordinates(contingency))
"""


def run_correspondence_analysis(
    df: pd.DataFrame,
    row: str,
    col: str,
) -> AnalysisResult:
    """
    Exécute une Analyse Factorielle des Correspondances (AFC).
    
    Pour un tableau de contingence croisant deux variables catégorielles.
    
    Args:
        df: DataFrame contenant les données.
        row: Nom de la variable en lignes.
        col: Nom de la variable en colonnes.
    
    Returns:
        AnalysisResult avec inertie, coordonnées lignes/colonnes, contributions.
    """
    execution_log: list[str] = []
    warnings: list[str] = []
    
    # 1. Validation des entrées
    if row not in df.columns:
        raise ValueError(f"La variable '{row}' n'existe pas dans le DataFrame.")
    if col not in df.columns:
        raise ValueError(f"La variable '{col}' n'existe pas dans le DataFrame.")
    
    # 2. Table de contingence
    contingency = pd.crosstab(df[row], df[col])
    n_obs = contingency.values.sum()
    
    if contingency.shape[0] < 2 or contingency.shape[1] < 2:
        raise ValueError("Les deux variables doivent avoir au moins 2 modalités chacune.")
    
    # Vérifier les fréquences
    min_freq = contingency.values.min()
    if min_freq < 5:
        warnings.append(
            f"Fréquence minimale dans la table de contingence : {min_freq} < 5. "
            "L'AFC peut être instable avec de faibles effectifs."
        )
    
    execution_log.append(f"Table de contingence : {contingency.shape[0]} lignes × {contingency.shape[1]} colonnes")
    execution_log.append(f"Effectif total : {n_obs}")
    
    # 3. AFC
    n_components = min(contingency.shape) - 1
    ca = prince.CA(
        n_components=n_components,
        n_iter=3,
        random_state=42,
    )
    ca = ca.fit(contingency)
    
    # 4. Extraction des résultats
    # Inertie expliquée
    explained_inertia_df = pd.DataFrame({
        "Axe": [f"Dim{i+1}" for i in range(n_components)],
        "Valeur propre": ca.eigenvalues_,
        "Inertie expliquée (%)": ca.percentage_of_variance_,
        "Inertie cumulée (%)": ca.cumulative_percentage_of_variance_,
    })
    
    # Coordonnées lignes
    row_coords = ca.row_coordinates(contingency)
    row_coords.index.name = row
    row_coords.columns = [f"Dim{i+1}" for i in range(n_components)]
    row_coords_reset = row_coords.reset_index()
    
    # Coordonnées colonnes
    col_coords = ca.column_coordinates(contingency)
    col_coords.index.name = col
    col_coords.columns = [f"Dim{i+1}" for i in range(n_components)]
    col_coords_reset = col_coords.reset_index()
    
    # Contributions
    row_contrib = ca.row_contributions_
    row_contrib.index.name = row
    row_contrib.columns = [f"Dim{i+1}" for i in range(n_components)]
    
    col_contrib = ca.column_contributions_
    col_contrib.index.name = col
    col_contrib.columns = [f"Dim{i+1}" for i in range(n_components)]
    
    # 5. Assemblage du résultat
    model_metrics: dict[str, Any] = {
        "method_family": AFC_SPEC.family,
        "n_obs_used": int(n_obs),
        "n_rows": contingency.shape[0],
        "n_cols": contingency.shape[1],
        "n_components": n_components,
        "total_inertia": float(ca.total_inertia_),
        "tables": {
            "explained_inertia": explained_inertia_df.to_dict(orient="records"),
            "row_coordinates": row_coords_reset.to_dict(orient="records"),
            "col_coordinates": col_coords_reset.to_dict(orient="records"),
            "row_contributions": row_contrib.reset_index().to_dict(orient="records"),
            "col_contributions": col_contrib.reset_index().to_dict(orient="records"),
        }
    }
    
    generated_code = _generate_ca_code({"row": row, "col": col})
    
    # Diagnostics
    diagnostics = run_all_ca_diagnostics(
        contingency=contingency.to_numpy(),
        total_inertia=ca.total_inertia_,
        min_freq=min_freq,
    )
    
    return AnalysisResult(
        method=AFC_SPEC.method_id,
        dataset_id="",
        variables={row: {"role": "row"}, col: {"role": "col"}},
        sample_size=int(n_obs),
        preprocessing=[f"Table de contingence {row} × {col}"],
        estimates={},
        standard_errors={},
        confidence_intervals={},
        p_values={},
        model_metrics=model_metrics,
        diagnostics=diagnostics,
        warnings=warnings,
        assumptions_checked=AFC_SPEC.assumptions,
        generated_code=generated_code,
        execution_log=execution_log,
        software_versions={"prince": "installed"},
    )


# ============================================================================
# 2. ACM (Analyse des Correspondances Multiples)
# ============================================================================

MCA_SPEC = MethodSpec(
    method_id="multiple_correspondence_analysis",
    label_fr="Analyse des Correspondances Multiples (ACM)",
    family="multivariate",
    engine="python",
    outcome_types=["categorical"],
    predictor_types=["categorical"],
    min_sample_size=30,
    assumptions=[
        "Variables catégorielles (nominales ou ordinales)",
        "Taille d'échantillon suffisante",
        "Pas de catégorie vide",
    ],
    reference_impl="prince.MCA",
    r_reference="FactoMineR::MCA",
    phase=20,
    extra="multivariate",
    default_params={},
)


def _generate_mca_code(params: dict[str, Any]) -> str:
    """Génère le code Python reproductible pour l'ACM."""
    df_var = str(params.get("df_var", "df"))
    variables = list(params["variables"])
    return f"""import pandas as pd
import prince

# 1. Chargement des données
# df = pd.read_csv("donnees.csv")
df = {df_var}
variables = {variables!r}

# 2. Sélection des variables
X = df[variables]

# 3. ACM
mca = prince.MCA(
    n_components=len(variables),
    n_iter=3,
    random_state=42,
)
mca = mca.fit(X)

# 4. Résultats
print("\\nValeurs propres :", mca.eigenvalues_)
print("\\nInertie expliquée (%):", mca.explained_inertia_ * 100)
print("\\nCoordonnées des variables :")
print(mca.column_coordinates(X))
"""


def run_multiple_correspondence_analysis(
    df: pd.DataFrame,
    variables: list[str],
) -> AnalysisResult:
    """
    Exécute une Analyse des Correspondances Multiples (ACM).
    
    Pour l'analyse de plusieurs variables catégorielles simultanément.
    
    Args:
        df: DataFrame contenant les données.
        variables: Liste des noms des variables catégorielles à analyser.
    
    Returns:
        AnalysisResult avec inertie, coordonnées variables/individus, contributions.
    """
    execution_log: list[str] = []
    warnings: list[str] = []
    
    # 1. Validation des entrées
    if not variables:
        raise ValueError("La liste des variables ne peut pas être vide.")
    if len(variables) < 2:
        raise ValueError("L'ACM nécessite au moins 2 variables catégorielles.")
    
    missing_vars = [v for v in variables if v not in df.columns]
    if missing_vars:
        raise ValueError(f"Variables manquantes dans le DataFrame : {missing_vars}")
    
    X = df[variables]
    n_obs_before = len(X)
    X = X.dropna()
    n_obs_after = len(X)
    
    if n_obs_after < MCA_SPEC.min_sample_size:
        raise ValueError(
            f"Nombre d'observations insuffisant après suppression des NA : "
            f"{n_obs_after} < {MCA_SPEC.min_sample_size}"
        )
    
    preprocessing: list[str] = []
    if n_obs_before != n_obs_after:
        preprocessing.append(f"Suppression de {n_obs_before - n_obs_after} lignes contenant des valeurs manquantes.")
        execution_log.append(preprocessing[0])
    
    # Vérifier que toutes les variables sont catégorielles
    for var in variables:
        if X[var].dtype not in ['object', 'category', 'string']:
            warnings.append(
                f"La variable '{var}' n'est pas de type catégoriel. "
                "Conversion implicite en catégorie."
            )
            X[var] = X[var].astype('category')
    
    execution_log.append(f"Variables analysées : {len(variables)}")
    execution_log.append(f"Effectif : {n_obs_after}")
    
    # 2. ACM
    n_components = len(variables)
    mca = prince.MCA(
        n_components=n_components,
        n_iter=3,
        random_state=42,
    )
    mca = mca.fit(X)
    
    # 3. Extraction des résultats
    # Inertie expliquée
    explained_inertia_df = pd.DataFrame({
        "Axe": [f"Dim{i+1}" for i in range(n_components)],
        "Valeur propre": mca.eigenvalues_,
        "Inertie expliquée (%)": mca.percentage_of_variance_,
        "Inertie cumulée (%)": mca.cumulative_percentage_of_variance_,
    })
    
    # Coordonnées des variables (modalités)
    col_coords = mca.column_coordinates(X)
    col_coords.columns = [f"Dim{i+1}" for i in range(n_components)]
    
    # Coordonnées des individus
    row_coords = mca.row_coordinates(X)
    row_coords.columns = [f"Dim{i+1}" for i in range(n_components)]
    
    # Contributions des variables
    col_contrib = mca.column_contributions_
    col_contrib.columns = [f"Dim{i+1}" for i in range(n_components)]
    
    # 4. Assemblage du résultat
    model_metrics: dict[str, Any] = {
        "method_family": MCA_SPEC.family,
        "n_obs_used": n_obs_after,
        "n_obs_dropped": n_obs_before - n_obs_after,
        "n_variables": len(variables),
        "n_components": n_components,
        "total_inertia": float(mca.total_inertia_),
        "tables": {
            "explained_inertia": explained_inertia_df.to_dict(orient="records"),
            "variable_coordinates": col_coords.reset_index().to_dict(orient="records"),
            "individual_coordinates": row_coords.reset_index().to_dict(orient="records"),
            "variable_contributions": col_contrib.reset_index().to_dict(orient="records"),
        }
    }
    
    generated_code = _generate_mca_code({"variables": variables})
    
    # Diagnostics
    diagnostics = run_all_ca_diagnostics(
        contingency=None,
        total_inertia=mca.total_inertia_,
        min_freq=None,
        is_mca=True,
    )
    
    return AnalysisResult(
        method=MCA_SPEC.method_id,
        dataset_id="",
        variables={v: {"role": "variable"} for v in variables},
        sample_size=n_obs_after,
        preprocessing=preprocessing,
        estimates={},
        standard_errors={},
        confidence_intervals={},
        p_values={},
        model_metrics=model_metrics,
        diagnostics=diagnostics,
        warnings=warnings,
        assumptions_checked=MCA_SPEC.assumptions,
        generated_code=generated_code,
        execution_log=execution_log,
        software_versions={"prince": "installed"},
    )


# Enregistrement dans le registre au chargement du module
register_method(AFC_SPEC, run_correspondence_analysis)
register_method(MCA_SPEC, run_multiple_correspondence_analysis)
register_codegen(AFC_SPEC.method_id, _generate_ca_code)
register_codegen(MCA_SPEC.method_id, _generate_mca_code)