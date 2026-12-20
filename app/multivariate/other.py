"""Méthodes multivariées secondaires V2.
Implémente : MDS, Corrélation Canonique, PLS, ICA, Procrustes.
"""
from __future__ import annotations

import logging
import platform
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.linalg import orthogonal_procrustes
from sklearn.cross_decomposition import CCA, PLSCanonical, PLSRegression
from sklearn.decomposition import FastICA
from sklearn.manifold import MDS
from sklearn.preprocessing import StandardScaler

from app.diagnostics.checks_multivariate import run_all_other_diagnostics
from app.results.codegen import register_codegen
from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, register_method

logger = logging.getLogger(__name__)

# ============================================================================
# 1. MDS (Multidimensional Scaling)
# ============================================================================

MDS_SPEC = MethodSpec(
    method_id="mds",
    label_fr="Mise à l'échelle Multidimensionnelle (MDS)",
    family="multivariate",
    engine="python",
    outcome_types=["continuous"],
    predictor_types=[],
    min_sample_size=10,
    assumptions=[
        "Distances/dissimilarités entre objets",
        "Relation monotone entre distances observées et ajustées",
    ],
    reference_impl="sklearn.manifold.MDS",
    r_reference="stats::cmdscale / MASS::isoMDS",
    phase=20,
    extra="multivariate",
    default_params={"n_components": 2, "metric": True, "dissimilarity": "euclidean"},
)


def _generate_mds_code(params: dict[str, Any]) -> str:
    df_var = str(params.get("df_var", "df"))
    variables = params.get("variables")
    n_components = int(params.get("n_components", 2))
    metric = bool(params.get("metric", True))
    dissimilarity = str(params.get("dissimilarity", "euclidean"))
    standardize = bool(params.get("standardize", True))
    dissimilarity_str = f'"{dissimilarity}"' if dissimilarity != "precomputed" else '"precomputed"'
    # Use format() to avoid nested f-string issues
    template = """import pandas as pd
import numpy as np
from sklearn.manifold import MDS
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import pdist, squareform

# 1. Chargement
# df = pd.read_csv("donnees.csv")
df = {df_var}
variables = {variables!r}

# 2. Préparation
if variables:
    X = df[variables].dropna()
    if {standardize}:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = X.values
    # Calculer distances
    dist_matrix = pdist(X_scaled, metric="euclidean")
else:
    # Matrice de dissimilarités fournie
    dist_matrix = pdist(df.values)  # À adapter selon la source

# 3. MDS
mds = MDS(
    n_components={n_components},
    metric={metric},
    dissimilarity={dissimilarity_str},
    random_state=42,
)
embedding = mds.fit_transform(squareform(dist_matrix))

# 4. Résultats
print("Stress (Kruskal) :", mds.stress_)
print("Coordonnées MDS :")
print(pd.DataFrame(embedding, columns=[f"Dim{{i+1}}" for i in range({n_components})]))
"""
    return template.format(
        df_var=df_var,
        variables=variables,
        standardize=standardize,
        n_components=n_components,
        metric=metric,
        dissimilarity_str=dissimilarity_str,
    )


def run_mds(
    df: pd.DataFrame,
    variables: list[str] | None = None,
    n_components: int = 2,
    metric: bool = True,
    dissimilarity: Literal["euclidean", "precomputed"] = "euclidean",
    standardize: bool = True,
) -> AnalysisResult:
    """
    Exécute une Mise à l'Échelle Multidimensionnelle (MDS).
    
    Représente des objets dans un espace de basse dimension
    en préservant au mieux les distances/dissimilarités.
    
    Args:
        df: DataFrame contenant les variables OU une matrice de dissimilarités.
        variables: Variables à utiliser (None si dissimilarity="precomputed").
        n_components: Dimension de l'espace de sortie.
        metric: MDS métrique (True) ou non-métrique (False).
        dissimilarity: "euclidean" (calculé depuis variables) ou "precomputed" (df = matrice).
        standardize: Standardiser les variables avant calcul distances.
    
    Returns:
        AnalysisResult avec coordonnées MDS, stress, inertie.
    """
    execution_log: list[str] = []
    warnings: list[str] = []
    
    if dissimilarity == "precomputed":
        if variables is not None:
            warnings.append("variables ignoré car dissimilarity='precomputed'.")
        # df est supposé être une matrice de dissimilarités carrée
        dist_matrix = squareform(df.values) if df.shape[0] == df.shape[1] else df.values
        n_obs = df.shape[0]
        execution_log.append(f"Matrice de dissimilarités fournie : {df.shape}")
    else:
        if not variables:
            raise ValueError("variables requis si dissimilarity != 'precomputed'.")
        missing_vars = [v for v in variables if v not in df.columns]
        if missing_vars:
            raise ValueError(f"Variables manquantes : {missing_vars}")
        
        X_raw = df[variables]
        n_obs_before = len(X_raw)
        X = X_raw.dropna()
        n_obs_after = len(X)
        
        if n_obs_after < MDS_SPEC.min_sample_size:
            raise ValueError(f"Observations insuffisantes : {n_obs_after}")
        
        if standardize:
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            execution_log.append("Variables standardisées.")
        else:
            X_scaled = X.values
            execution_log.append("Variables non standardisées.")
        
        dist_matrix = pdist(X_scaled, metric="euclidean")
        n_obs = n_obs_after
    
    # MDS
    mds = MDS(
        n_components=n_components,
        metric=metric,
        dissimilarity=dissimilarity,
        random_state=42,
        normalized_stress="auto",
    )
    embedding = mds.fit_transform(squareform(dist_matrix))
    
    # Résultats
    coords_df = pd.DataFrame(
        embedding,
        columns=[f"Dim{i+1}" for i in range(n_components)],
    )
    
    model_metrics = {
        "method_family": MDS_SPEC.family,
        "n_obs_used": n_obs,
        "n_components": n_components,
        "metric": metric,
        "dissimilarity": dissimilarity,
        "stress": float(mds.stress_),
        "tables": {
            "coordinates": coords_df.to_dict(orient="records"),
        }
    }
    
    generated_code = _generate_mds_code(
        {
            "variables": variables,
            "n_components": n_components,
            "metric": metric,
            "dissimilarity": dissimilarity,
            "standardize": standardize,
        }
    )
    
    diagnostics = run_all_other_diagnostics(
        method="mds",
        stress=mds.stress_,
        n_obs=n_obs,
    )
    
    return AnalysisResult(
        method=MDS_SPEC.method_id,
        dataset_id="",
        variables={"variables": variables} if variables else {},
        sample_size=n_obs,
        preprocessing=[],
        estimates={},
        standard_errors={},
        confidence_intervals={},
        p_values={},
        model_metrics=model_metrics,
        diagnostics=diagnostics,
        warnings=warnings + [
            "MDS est une méthode exploratoire de visualisation. "
            "Le stress indique la qualité de l'ajustement (plus bas = mieux)."
        ],
        assumptions_checked=MDS_SPEC.assumptions,
        generated_code=generated_code,
        execution_log=execution_log,
        software_versions={"sklearn": "installed"},
    )


# ============================================================================
# 2. Corrélation Canonique (CCA)
# ============================================================================

CCA_SPEC = MethodSpec(
    method_id="canonical_correlation",
    label_fr="Analyse de Corrélation Canonique (CCA)",
    family="multivariate",
    engine="python",
    outcome_types=["continuous"],
    predictor_types=["continuous"],
    min_sample_size=30,
    assumptions=[
        "Deux ensembles de variables continues",
        "Linéalité des relations",
        "Multicolinéarité modérée",
        "Distribution normale multivariée",
    ],
    reference_impl="sklearn.cross_decomposition.CCA",
    r_reference="CCA::cc / stats::cancor",
    phase=20,
    extra="multivariate",
    default_params={"n_components": None, "max_iter": 500},
)


def _generate_cca_code(params: dict[str, Any]) -> str:
    df_var = str(params.get("df_var", "df"))
    x_vars = list(params["x_vars"])
    y_vars = list(params["y_vars"])
    n_components = params.get("n_components")
    standardize = bool(params.get("standardize", True))
    n_comp_str = "None" if n_components is None else str(n_components)
    return f"""import pandas as pd
import numpy as np
from sklearn.cross_decomposition import CCA
from sklearn.preprocessing import StandardScaler

# 1. Chargement
# df = pd.read_csv("donnees.csv")
df = {df_var}
x_vars = {x_vars!r}
y_vars = {y_vars!r}

# 2. Préparation
X = df[x_vars].dropna()
Y = df.loc[X.index, y_vars]
if {standardize}:
    scaler_x = StandardScaler()
    scaler_y = StandardScaler()
    X_scaled = scaler_x.fit_transform(X)
    Y_scaled = scaler_y.fit_transform(Y)
else:
    X_scaled = X.values
    Y_scaled = Y.values

# 3. CCA
cca = CCA(n_components={n_comp_str}, max_iter=500)
cca.fit(X_scaled, Y_scaled)

# 4. Résultats
X_c, Y_c = cca.transform(X_scaled, Y_scaled)
correlations = np.diag(np.corrcoef(X_c.T, Y_c.T)[:cca.n_components, cca.n_components:])
print("Corrélations canoniques :", correlations)
print("Poids X :", cca.x_weights_)
print("Poids Y :", cca.y_weights_)
"""


def run_cca(
    df: pd.DataFrame,
    x_vars: list[str],
    y_vars: list[str],
    n_components: int | None = None,
    standardize: bool = True,
) -> AnalysisResult:
    """
    Exécute une Analyse de Corrélation Canonique (CCA).
    
    Trouve des combinaisons linéaires de X et Y maximisant leur corrélation.
    
    Args:
        df: DataFrame contenant les données.
        x_vars: Premier ensemble de variables.
        y_vars: Second ensemble de variables.
        n_components: Nombre de paires canoniques (None = min(len(x_vars), len(y_vars))).
        standardize: Standardiser les variables.
    
    Returns:
        AnalysisResult avec corrélations canoniques, poids, scores.
    """
    execution_log: list[str] = []
    warnings: list[str] = []
    
    if not x_vars or not y_vars:
        raise ValueError("Les deux ensembles de variables (x_vars, y_vars) sont requis.")
    all_vars = x_vars + y_vars
    missing_vars = [v for v in all_vars if v not in df.columns]
    if missing_vars:
        raise ValueError(f"Variables manquantes : {missing_vars}")
    
    X_raw = df[x_vars]
    Y_raw = df[y_vars]
    n_obs_before = len(df)
    
    # Aligner les indices
    valid_idx = X_raw.notna().all(axis=1) & Y_raw.notna().all(axis=1)
    X = X_raw[valid_idx]
    Y = Y_raw[valid_idx]
    n_obs_after = len(X)
    
    if n_obs_after < CCA_SPEC.min_sample_size:
        raise ValueError(f"Observations insuffisantes : {n_obs_after}")
    
    if standardize:
        scaler_x = StandardScaler()
        scaler_y = StandardScaler()
        X_scaled = scaler_x.fit_transform(X)
        Y_scaled = scaler_y.fit_transform(Y)
        execution_log.append("Variables standardisées.")
    else:
        X_scaled = X.values
        Y_scaled = Y.values
        execution_log.append("Variables non standardisées.")
    
    max_components = min(len(x_vars), len(y_vars))
    if n_components is None:
        n_components = max_components
    n_components = min(n_components, max_components)
    execution_log.append(f"Composantes canoniques : {n_components}")
    
    cca = CCA(n_components=n_components, max_iter=500)
    cca.fit(X_scaled, Y_scaled)
    
    X_c, Y_c = cca.transform(X_scaled, Y_scaled)
    
    # Corrélations canoniques
    correlations = np.diag(np.corrcoef(X_c.T, Y_c.T)[:n_components, n_components:])
    execution_log.append(f"Corrélations canoniques : {correlations}")
    
    # Résultats
    corr_df = pd.DataFrame({
        "Composante": [f"CC{i+1}" for i in range(n_components)],
        "Corrélation canonique": correlations,
        "Corrélation²": correlations ** 2,
    })
    
    x_weights_df = pd.DataFrame(
        cca.x_weights_,
        index=x_vars,
        columns=[f"CC{i+1}" for i in range(n_components)],
    )
    y_weights_df = pd.DataFrame(
        cca.y_weights_,
        index=y_vars,
        columns=[f"CC{i+1}" for i in range(n_components)],
    )
    
    # Scores canoniques
    scores_df = pd.DataFrame(
        np.hstack([X_c, Y_c]),
        index=X.index,
        columns=[f"CC{i+1}_X" for i in range(n_components)] + [f"CC{i+1}_Y" for i in range(n_components)],
    )
    
    model_metrics = {
        "method_family": CCA_SPEC.family,
        "n_obs_used": n_obs_after,
        "n_obs_dropped": n_obs_before - n_obs_after,
        "n_x_vars": len(x_vars),
        "n_y_vars": len(y_vars),
        "n_components": n_components,
        "tables": {
            "canonical_correlations": corr_df.to_dict(orient="records"),
            "x_weights": x_weights_df.reset_index().to_dict(orient="records"),
            "y_weights": y_weights_df.reset_index().to_dict(orient="records"),
            "canonical_scores": scores_df.reset_index().to_dict(orient="records"),
        }
    }
    
    generated_code = _generate_cca_code(
        {
            "x_vars": x_vars,
            "y_vars": y_vars,
            "n_components": n_components,
            "standardize": standardize,
        }
    )
    
    diagnostics = run_all_other_diagnostics(
        method="cca",
        n_components=n_components,
        n_obs=n_obs_after,
    )
    
    return AnalysisResult(
        method=CCA_SPEC.method_id,
        dataset_id="",
        variables={**{v: {"role": "x"} for v in x_vars}, **{v: {"role": "y"} for v in y_vars}},
        sample_size=n_obs_after,
        preprocessing=[],
        estimates={},
        standard_errors={},
        confidence_intervals={},
        p_values={},
        model_metrics=model_metrics,
        diagnostics=diagnostics,
        warnings=warnings + [
            "CCA est sensible à la multicolinéarité. "
            "Envisagez régularisation ou PLS si variables nombreuses."
        ],
        assumptions_checked=CCA_SPEC.assumptions,
        generated_code=generated_code,
        execution_log=execution_log,
        software_versions={"sklearn": "installed"},
    )


# ============================================================================
# 3. PLS (Partial Least Squares)
# ============================================================================

PLS_SPEC = MethodSpec(
    method_id="pls_regression",
    label_fr="Régression PLS (Partial Least Squares)",
    family="multivariate",
    engine="python",
    outcome_types=["continuous"],
    predictor_types=["continuous"],
    min_sample_size=20,
    assumptions=[
        "Variables continues",
        "Relation linéaire X -> Y",
        "Multicolinéarité dans X gérée par composantes latentes",
    ],
    reference_impl="sklearn.cross_decomposition.PLSRegression",
    r_reference="pls::plsr",
    phase=20,
    extra="multivariate",
    default_params={"n_components": None, "max_iter": 500},
)


def _generate_pls_code(params: dict[str, Any]) -> str:
    df_var = str(params.get("df_var", "df"))
    x_vars = list(params["x_vars"])
    y_vars = list(params["y_vars"])
    n_components = params.get("n_components")
    standardize = bool(params.get("standardize", True))
    n_comp_str = "None" if n_components is None else str(n_components)
    return f"""import pandas as pd
import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import mean_squared_error, r2_score

# 1. Chargement
# df = pd.read_csv("donnees.csv")
df = {df_var}
x_vars = {x_vars!r}
y_vars = {y_vars!r}

# 2. Préparation
X = df[x_vars].dropna()
Y = df.loc[X.index, y_vars]
if {standardize}:
    scaler_x = StandardScaler()
    scaler_y = StandardScaler()
    X_scaled = scaler_x.fit_transform(X)
    Y_scaled = scaler_y.fit_transform(Y)
else:
    X_scaled = X.values
    Y_scaled = Y.values

# 3. PLS
pls = PLSRegression(n_components={n_comp_str}, max_iter=500)
pls.fit(X_scaled, Y_scaled)

# 4. Résultats
print("Coefficients :", pls.coef_)
print("Scores X :", pls.x_scores_)
print("Scores Y :", pls.y_scores_)
"""


def run_pls_regression(
    df: pd.DataFrame,
    x_vars: list[str],
    y_vars: list[str],
    n_components: int | None = None,
    standardize: bool = True,
) -> AnalysisResult:
    """
    Exécute une Régression PLS (Partial Least Squares).
    
    Pour modélisation X -> Y avec multicolinéarité et variables nombreuses.
    
    Args:
        df: DataFrame contenant les données.
        x_vars: Variables prédictives.
        y_vars: Variables cibles (une ou plusieurs).
        n_components: Nombre de composantes (None = min(len(x_vars), len(y_vars), n_obs//2)).
        standardize: Standardiser les variables.
    
    Returns:
        AnalysisResult avec coefficients, scores, métriques CV.
    """
    execution_log: list[str] = []
    warnings: list[str] = []
    
    if not x_vars or not y_vars:
        raise ValueError("x_vars et y_vars requis.")
    all_vars = x_vars + y_vars
    missing_vars = [v for v in all_vars if v not in df.columns]
    if missing_vars:
        raise ValueError(f"Variables manquantes : {missing_vars}")
    
    X_raw = df[x_vars]
    Y_raw = df[y_vars]
    n_obs_before = len(df)
    
    valid_idx = X_raw.notna().all(axis=1) & Y_raw.notna().all(axis=1)
    X = X_raw[valid_idx]
    Y = Y_raw[valid_idx]
    n_obs_after = len(X)
    
    if n_obs_after < PLS_SPEC.min_sample_size:
        raise ValueError(f"Observations insuffisantes : {n_obs_after}")
    
    if standardize:
        scaler_x = StandardScaler()
        scaler_y = StandardScaler()
        X_scaled = scaler_x.fit_transform(X)
        Y_scaled = scaler_y.fit_transform(Y)
        execution_log.append("Variables standardisées.")
    else:
        X_scaled = X.values
        Y_scaled = Y.values
        execution_log.append("Variables non standardisées.")
    
    max_components = min(len(x_vars), len(y_vars), n_obs_after // 2)
    if n_components is None:
        n_components = max_components
    n_components = min(n_components, max_components)
    execution_log.append(f"Composantes PLS : {n_components}")
    
    pls = PLSRegression(n_components=n_components, max_iter=500)
    pls.fit(X_scaled, Y_scaled)
    
    # Métriques
    Y_pred = pls.predict(X_scaled)
    mse = np.mean((Y_scaled - Y_pred) ** 2)
    r2 = 1 - mse / np.var(Y_scaled, axis=0).mean()
    execution_log.append(f"MSE (entraînement) : {mse:.4f}")
    execution_log.append(f"R² moyen : {r2:.4f}")
    
    # Résultats
    coef_df = pd.DataFrame(
        pls.coef_,
        index=y_vars,
        columns=x_vars,
    )
    
    x_scores_df = pd.DataFrame(
        pls.x_scores_,
        index=X.index,
        columns=[f"Comp{i+1}" for i in range(n_components)],
    )
    y_scores_df = pd.DataFrame(
        pls.y_scores_,
        index=X.index,
        columns=[f"Comp{i+1}" for i in range(n_components)],
    )
    
    model_metrics = {
        "method_family": PLS_SPEC.family,
        "n_obs_used": n_obs_after,
        "n_obs_dropped": n_obs_before - n_obs_after,
        "n_x_vars": len(x_vars),
        "n_y_vars": len(y_vars),
        "n_components": n_components,
        "mse": float(mse),
        "r2": float(r2),
        "tables": {
            "coefficients": coef_df.reset_index().to_dict(orient="records"),
            "x_scores": x_scores_df.reset_index().to_dict(orient="records"),
            "y_scores": y_scores_df.reset_index().to_dict(orient="records"),
        }
    }
    
    generated_code = _generate_pls_code(
        {
            "x_vars": x_vars,
            "y_vars": y_vars,
            "n_components": n_components,
            "standardize": standardize,
        }
    )
    
    diagnostics = run_all_other_diagnostics(
        method="pls",
        n_components=n_components,
        n_obs=n_obs_after,
    )
    
    return AnalysisResult(
        method=PLS_SPEC.method_id,
        dataset_id="",
        variables={**{v: {"role": "x"} for v in x_vars}, **{v: {"role": "y"} for v in y_vars}},
        sample_size=n_obs_after,
        preprocessing=[],
        estimates={},
        standard_errors={},
        confidence_intervals={},
        p_values={},
        model_metrics=model_metrics,
        diagnostics=diagnostics,
        warnings=warnings + [
            "PLS gère la multicolinéarité mais les composantes sont difficiles à interpréter."
        ],
        assumptions_checked=PLS_SPEC.assumptions,
        generated_code=generated_code,
        execution_log=execution_log,
        software_versions={"sklearn": "installed"},
    )


# ============================================================================
# 4. ICA (Independent Component Analysis)
# ============================================================================

ICA_SPEC = MethodSpec(
    method_id="ica",
    label_fr="Analyse en Composantes Indépendantes (ICA)",
    family="multivariate",
    engine="python",
    outcome_types=["continuous"],
    predictor_types=[],
    min_sample_size=50,
    assumptions=[
        "Variables continues",
        "Sources statistiquement indépendantes",
        "Distribution non-gaussienne des sources",
    ],
    reference_impl="sklearn.decomposition.FastICA",
    r_reference="fastICA::fastICA",
    phase=20,
    extra="multivariate",
    default_params={"n_components": None, "max_iter": 1000, "tol": 1e-4},
)


def _generate_ica_code(params: dict[str, Any]) -> str:
    df_var = str(params.get("df_var", "df"))
    variables = list(params["variables"])
    n_components = params.get("n_components")
    standardize = bool(params.get("standardize", True))
    n_comp_str = "None" if n_components is None else str(n_components)
    return f"""import pandas as pd
import numpy as np
from sklearn.decomposition import FastICA
from sklearn.preprocessing import StandardScaler

# 1. Chargement
# df = pd.read_csv("donnees.csv")
df = {df_var}
variables = {variables!r}

# 2. Préparation
X = df[variables].dropna()
if {standardize}:
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
else:
    X_scaled = X.values

# 3. ICA
ica = FastICA(n_components={n_comp_str}, max_iter=1000, tol=1e-4, random_state=42)
S = ica.fit_transform(X_scaled)
A = ica.mixing_

# 4. Résultats
print("Sources indépendantes (S) :")
print(pd.DataFrame(S, columns=[f"IC{{i+1}}" for i in range(S.shape[1])]))
print("\\nMatrice de mélange (A) :")
print(pd.DataFrame(A, index=variables))
"""


def run_ica(
    df: pd.DataFrame,
    variables: list[str],
    n_components: int | None = None,
    standardize: bool = True,
) -> AnalysisResult:
    """
    Exécute une Analyse en Composantes Indépendantes (ICA).
    
    Sépare un signal mixte en sources statistiques indépendantes.
    
    Args:
        df: DataFrame contenant les données.
        variables: Variables observées (signaux mixtes).
        n_components: Nombre de composantes indépendantes (None = toutes).
        standardize: Standardiser les variables.
    
    Returns:
        AnalysisResult avec sources indépendantes, matrice de mélange.
    """
    execution_log: list[str] = []
    warnings: list[str] = []
    
    if not variables:
        raise ValueError("La liste des variables ne peut pas être vide.")
    missing_vars = [v for v in variables if v not in df.columns]
    if missing_vars:
        raise ValueError(f"Variables manquantes : {missing_vars}")
    
    X_raw = df[variables]
    n_obs_before = len(X_raw)
    X = X_raw.dropna()
    n_obs_after = len(X)
    
    if n_obs_after < ICA_SPEC.min_sample_size:
        raise ValueError(f"Observations insuffisantes : {n_obs_after} < {ICA_SPEC.min_sample_size}")
    
    if standardize:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        execution_log.append("Variables standardisées.")
    else:
        X_scaled = X.values
        execution_log.append("Variables non standardisées.")
    
    if n_components is None:
        n_components = len(variables)
    n_components = min(n_components, len(variables))
    execution_log.append(f"Composantes indépendantes : {n_components}")
    
    ica = FastICA(n_components=n_components, max_iter=1000, tol=1e-4, random_state=42)
    S = ica.fit_transform(X_scaled)
    A = ica.mixing_
    
    # Résultats
    sources_df = pd.DataFrame(
        S,
        index=X.index,
        columns=[f"IC{i+1}" for i in range(n_components)],
    )
    
    mixing_df = pd.DataFrame(
        A,
        index=variables,
        columns=[f"IC{i+1}" for i in range(n_components)],
    )
    
    model_metrics = {
        "method_family": ICA_SPEC.family,
        "n_obs_used": n_obs_after,
        "n_obs_dropped": n_obs_before - n_obs_after,
        "n_components": n_components,
        "standardized": standardize,
        "tables": {
            "independent_components": sources_df.reset_index().to_dict(orient="records"),
            "mixing_matrix": mixing_df.reset_index().to_dict(orient="records"),
        }
    }
    
    generated_code = _generate_ica_code(
        {
            "variables": variables,
            "n_components": n_components,
            "standardize": standardize,
        }
    )
    
    diagnostics = run_all_other_diagnostics(
        method="ica",
        n_components=n_components,
        n_obs=n_obs_after,
    )
    
    return AnalysisResult(
        method=ICA_SPEC.method_id,
        dataset_id="",
        variables={"variables": variables},
        sample_size=n_obs_after,
        preprocessing=[],
        estimates={},
        standard_errors={},
        confidence_intervals={},
        p_values={},
        model_metrics=model_metrics,
        diagnostics=diagnostics,
        warnings=warnings + [
            "ICA suppose sources indépendantes et non-gaussiennes. "
            "L'ordre et le signe des composantes sont arbitraires."
        ],
        assumptions_checked=ICA_SPEC.assumptions,
        generated_code=generated_code,
        execution_log=execution_log,
        software_versions={"sklearn": "installed"},
    )


# ============================================================================
# 5. Procrustes
# ============================================================================

PROCRUSTES_SPEC = MethodSpec(
    method_id="procrustes",
    label_fr="Analyse de Procrustes",
    family="multivariate",
    engine="python",
    outcome_types=["continuous"],
    predictor_types=["continuous"],
    min_sample_size=10,
    assumptions=[
        "Deux configurations de points (mêmes observations)",
        "Relation linéaire entre configurations",
    ],
    reference_impl="scipy.linalg.orthogonal_procrustes",
    r_reference="vegan::procrustes",
    phase=20,
    extra="multivariate",
    default_params={},
)


def _generate_procrustes_code(params: dict[str, Any]) -> str:
    df_var = str(params.get("df_var", "df"))
    x_vars = list(params["x_vars"])
    y_vars = list(params["y_vars"])
    standardize = bool(params.get("standardize", True))
    return f"""import pandas as pd
import numpy as np
from scipy.linalg import orthogonal_procrustes
from sklearn.preprocessing import StandardScaler

# 1. Chargement
# df = pd.read_csv("donnees.csv")
df = {df_var}
x_vars = {x_vars!r}
y_vars = {y_vars!r}

# 2. Préparation
X = df[x_vars].dropna()
Y = df.loc[X.index, y_vars]
if {standardize}:
    scaler_x = StandardScaler()
    scaler_y = StandardScaler()
    X_scaled = scaler_x.fit_transform(X)
    Y_scaled = scaler_y.fit_transform(Y)
else:
    X_scaled = X.values
    Y_scaled = Y.values

# 3. Procrustes
R, scale = orthogonal_procrustes(X_scaled, Y_scaled)
Y_transformed = scale * Y_scaled @ R.T

# 4. Résultats
disparity = np.sum((X_scaled - Y_transformed) ** 2)
print("Disparité (somme carrés) :", disparity)
print("Échelle :", scale)
print("Rotation :", R)
"""


def run_procrustes(
    df: pd.DataFrame,
    x_vars: list[str],
    y_vars: list[str],
    standardize: bool = True,
) -> AnalysisResult:
    """
    Exécute une Analyse de Procrustes.
    
    Superpose deux configurations de points par translation, rotation, mise à l'échelle.
    
    Args:
        df: DataFrame contenant les données.
        x_vars: Première configuration (variables).
        y_vars: Seconde configuration (variables).
        standardize: Standardiser les variables.
    
    Returns:
        AnalysisResult avec matrice de rotation, échelle, disparité.
    """
    execution_log: list[str] = []
    warnings: list[str] = []
    
    if not x_vars or not y_vars:
        raise ValueError("Les deux ensembles de variables (x_vars, y_vars) sont requis.")
    all_vars = x_vars + y_vars
    missing_vars = [v for v in all_vars if v not in df.columns]
    if missing_vars:
        raise ValueError(f"Variables manquantes : {missing_vars}")
    if len(x_vars) != len(y_vars):
        raise ValueError("Les deux configurations doivent avoir le même nombre de variables.")
    
    X_raw = df[x_vars]
    Y_raw = df[y_vars]
    n_obs_before = len(df)
    
    valid_idx = X_raw.notna().all(axis=1) & Y_raw.notna().all(axis=1)
    X = X_raw[valid_idx]
    Y = Y_raw[valid_idx]
    n_obs_after = len(X)
    
    if n_obs_after < PROCRUSTES_SPEC.min_sample_size:
        raise ValueError(f"Observations insuffisantes : {n_obs_after}")
    
    if standardize:
        scaler_x = StandardScaler()
        scaler_y = StandardScaler()
        X_scaled = scaler_x.fit_transform(X)
        Y_scaled = scaler_y.fit_transform(Y)
        execution_log.append("Configurations standardisées.")
    else:
        X_scaled = X.values
        Y_scaled = Y.values
        execution_log.append("Configurations non standardisées.")
    
    # Procrustes
    R, scale = orthogonal_procrustes(X_scaled, Y_scaled)
    # Note: scale is sum of singular values, NOT a scaling factor for transformation
    Y_transformed = Y_scaled @ R.T
    
    # Disparité (somme des carrés des résidus)
    disparity = np.sum((X_scaled - Y_transformed) ** 2)
    execution_log.append(f"Disparité : {disparity:.6f}, Somme valeurs singulières : {scale:.6f}")
    
    model_metrics = {
        "method_family": PROCRUSTES_SPEC.family,
        "n_obs_used": n_obs_after,
        "n_obs_dropped": n_obs_before - n_obs_after,
        "n_variables": len(x_vars),
        "disparity": float(disparity),
        "sum_singular_values": float(scale),
        "tables": {
            "rotation_matrix": pd.DataFrame(R).to_dict(orient="records"),
        }
    }
    
    generated_code = _generate_procrustes_code(
        {
            "x_vars": x_vars,
            "y_vars": y_vars,
            "standardize": standardize,
        }
    )
    
    diagnostics = run_all_other_diagnostics(
        method="procrustes",
        disparity=disparity,
        n_obs=n_obs_after,
    )
    
    return AnalysisResult(
        method=PROCRUSTES_SPEC.method_id,
        dataset_id="",
        variables={**{v: {"role": "x"} for v in x_vars}, **{v: {"role": "y"} for v in y_vars}},
        sample_size=n_obs_after,
        preprocessing=[],
        estimates={},
        standard_errors={},
        confidence_intervals={},
        p_values={},
        model_metrics=model_metrics,
        diagnostics=diagnostics,
        warnings=warnings + [
            "Procrustes aligne deux configurations. "
            "La disparité mesure la qualité du alignement."
        ],
        assumptions_checked=PROCRUSTES_SPEC.assumptions,
        generated_code=generated_code,
        execution_log=execution_log,
        software_versions={"scipy": "installed"},
    )


# Enregistrement dans le registre au chargement du module
register_method(MDS_SPEC, run_mds)
register_method(CCA_SPEC, run_cca)
register_method(PLS_SPEC, run_pls_regression)
register_method(ICA_SPEC, run_ica)
register_method(PROCRUSTES_SPEC, run_procrustes)

register_codegen(MDS_SPEC.method_id, _generate_mds_code)
register_codegen(CCA_SPEC.method_id, _generate_cca_code)
register_codegen(PLS_SPEC.method_id, _generate_pls_code)
register_codegen(ICA_SPEC.method_id, _generate_ica_code)
register_codegen(PROCRUSTES_SPEC.method_id, _generate_procrustes_code)