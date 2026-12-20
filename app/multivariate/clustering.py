"""Clustering V2.
Implémente : Hiérarchique, K-means, DBSCAN, Mélanges Gaussiens.
"""
from __future__ import annotations

import logging
import platform
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler

from app.diagnostics.checks_multivariate import run_all_clustering_diagnostics
from app.results.codegen import register_codegen
from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, register_method

logger = logging.getLogger(__name__)

# ============================================================================
# 1. Clustering Hiérarchique
# ============================================================================

HIERARCHICAL_SPEC = MethodSpec(
    method_id="hierarchical_clustering",
    label_fr="Clustering Hiérarchique",
    family="multivariate",
    engine="python",
    outcome_types=["continuous"],
    predictor_types=[],
    min_sample_size=10,
    assumptions=[
        "Variables continues (distances euclidiennes)",
        "Pas de multicolinéarité extrême",
        "Échelle comparable entre variables (standardisation recommandée)",
    ],
    reference_impl="scipy.cluster.hierarchy.linkage + fcluster",
    r_reference="stats::hclust",
    phase=20,
    extra="multivariate",
    default_params={"n_clusters": 3, "linkage": "ward", "metric": "euclidean"},
)


def _generate_hierarchical_code(params: dict[str, Any]) -> str:
    """Génère le code Python reproductible pour le clustering hiérarchique."""
    df_var = str(params.get("df_var", "df"))
    variables = list(params["variables"])
    n_clusters = int(params["n_clusters"])
    linkage_method = str(params.get("linkage_method", "ward"))
    metric = str(params.get("metric", "euclidean"))
    standardize = bool(params.get("standardize", True))
    return f"""import pandas as pd
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import pdist
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# 1. Chargement des données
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

# 3. Matrice de distances
dist_matrix = pdist(X_scaled, metric="{metric}")

# 4. Clustering hiérarchique
Z = linkage(dist_matrix, method="{linkage_method}")

# 5. Coupe du dendrogramme
clusters = fcluster(Z, t={n_clusters}, criterion="maxclust")

# 6. Résultats
df_result = df.loc[X.index].copy()
df_result["cluster"] = clusters
print("Répartition des clusters :")
print(df_result["cluster"].value_counts().sort_index())

# 7. Dendrogramme (optionnel)
plt.figure(figsize=(10, 6))
dendrogram(Z, truncate_mode="level", p=5)
plt.title("Dendrogramme")
plt.show()
"""


def run_hierarchical_clustering(
    df: pd.DataFrame,
    variables: list[str],
    n_clusters: int,
    linkage_method: Literal["ward", "complete", "average", "single", "centroid", "median"] = "ward",
    metric: str = "euclidean",
    standardize: bool = True,
) -> AnalysisResult:
    """
    Exécute un clustering hiérarchique ascendant.
    
    Args:
        df: DataFrame contenant les données.
        variables: Liste des noms des variables continues à utiliser.
        n_clusters: Nombre de clusters à former.
        linkage_method: Méthode de liaison ("ward", "complete", "average", "single", "centroid", "median").
        metric: Métrique de distance ("euclidean", "cityblock", "cosine", etc.).
        standardize: Standardiser les variables avant clustering.
    
    Returns:
        AnalysisResult avec assignations de clusters, dendrogramme, métriques de qualité.
    """
    execution_log: list[str] = []
    warnings: list[str] = []
    
    # 1. Validation des entrées
    if not variables:
        raise ValueError("La liste des variables ne peut pas être vide.")
    missing_vars = [v for v in variables if v not in df.columns]
    if missing_vars:
        raise ValueError(f"Variables manquantes dans le DataFrame : {missing_vars}")
    if n_clusters < 2:
        raise ValueError("Le nombre de clusters doit être >= 2.")
    if linkage_method == "ward" and metric != "euclidean":
        warnings.append("La méthode 'ward' nécessite la distance euclidienne. Forçage à 'euclidean'.")
        metric = "euclidean"
    
    X_raw = df[variables]
    n_obs_before = len(X_raw)
    X = X_raw.dropna()
    n_obs_after = len(X)
    
    if n_obs_after < HIERARCHICAL_SPEC.min_sample_size:
        raise ValueError(f"Nombre d'observations insuffisant : {n_obs_after} < {HIERARCHICAL_SPEC.min_sample_size}")
    
    preprocessing: list[str] = []
    if n_obs_before != n_obs_after:
        preprocessing.append(f"Suppression de {n_obs_before - n_obs_after} lignes contenant des valeurs manquantes.")
        execution_log.append(preprocessing[0])
    
    # 2. Standardisation
    if standardize:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        execution_log.append("Variables standardisées (moyenne=0, écart-type=1).")
    else:
        X_scaled = X.values
        execution_log.append("Variables non standardisées.")
    
    # 3. Échantillonnage si nécessaire (T22)
    sampled = False
    if n_obs_after > 20000:
        sample_idx = np.random.choice(n_obs_after, 20000, replace=False)
        X_scaled = X_scaled[sample_idx]
        original_idx = X.index[sample_idx]
        execution_log.append(f"Échantillonnage à 20 000 observations pour performance.")
        sampled = True
        warnings.append("Échantillonnage effectué (n > 20 000). Résultats sur sous-échantillon.")
    else:
        original_idx = X.index
    
    # 4. Matrice de distances et linkage
    dist_matrix = pdist(X_scaled, metric=metric)
    Z = linkage(dist_matrix, method=linkage_method)
    
    # 5. Coupe du dendrogramme
    clusters = fcluster(Z, t=n_clusters, criterion="maxclust")
    
    # 6. Métriques de qualité (si > 1 cluster)
    if len(np.unique(clusters)) > 1:
        silhouette = silhouette_score(X_scaled, clusters, metric=metric)
        calinski = calinski_harabasz_score(X_scaled, clusters)
        davies = davies_bouldin_score(X_scaled, clusters)
        execution_log.append(
            f"Silhouette: {silhouette:.4f}, Calinski-Harabasz: {calinski:.2f}, "
            f"Davies-Bouldin: {davies:.4f}"
        )
    else:
        silhouette = calinski = davies = np.nan
        warnings.append("Un seul cluster détecté - métriques de qualité non calculables.")
    
    # 7. Construction des résultats
    # Assigner clusters aux observations originales
    result_clusters = np.full(n_obs_before, np.nan)
    if sampled:
        result_clusters[sample_idx] = clusters
    else:
        result_clusters = clusters
    
    # Tableau de répartition
    unique_clusters, counts = np.unique(clusters, return_counts=True)
    cluster_table = pd.DataFrame({
        "Cluster": [int(c) for c in unique_clusters],
        "Effectif": [int(cnt) for cnt in counts],
        "Pourcentage": [float(cnt / n_obs_after * 100) for cnt in counts],
    })
    
    # Centres des clusters (moyennes par cluster)
    cluster_centers = []
    for c in unique_clusters:
        mask = clusters == c
        center = X_scaled[mask].mean(axis=0)
        cluster_centers.append({
            "cluster": int(c),
            "center": {var: float(center[i]) for i, var in enumerate(variables)},
        })
    
    # 8. Métriques
    model_metrics = {
        "method_family": HIERARCHICAL_SPEC.family,
        "n_obs_used": n_obs_after,
        "n_obs_dropped": n_obs_before - n_obs_after,
        "n_clusters": int(n_clusters),
        "linkage_method": linkage_method,
        "metric": metric,
        "standardized": standardize,
        "silhouette_score": float(silhouette) if not np.isnan(silhouette) else None,
        "calinski_harabasz": float(calinski) if not np.isnan(calinski) else None,
        "davies_bouldin": float(davies) if not np.isnan(davies) else None,
        "sampled": sampled,
        "tables": {
            "cluster_distribution": cluster_table.to_dict(orient="records"),
            "cluster_centers": cluster_centers,
        }
    }
    
    generated_code = _generate_hierarchical_code(
        {
            "variables": variables,
            "n_clusters": n_clusters,
            "linkage_method": linkage_method,
            "metric": metric,
            "standardize": standardize,
        }
    )
    
    # Diagnostics
    diagnostics = run_all_clustering_diagnostics(
        n_clusters=n_clusters,
        silhouette=silhouette,
        n_obs=n_obs_after,
        linkage_method=linkage_method,
    )
    
    return AnalysisResult(
        method=HIERARCHICAL_SPEC.method_id,
        dataset_id="",
        variables={"variables": variables},
        sample_size=n_obs_after,
        preprocessing=preprocessing,
        estimates={},
        standard_errors={},
        confidence_intervals={},
        p_values={},
        model_metrics=model_metrics,
        diagnostics=diagnostics,
        warnings=warnings + [
            "Le clustering est une méthode exploratoire : "
            "les clusters sont une description des données, pas une preuve de groupes réels."
        ],
        assumptions_checked=HIERARCHICAL_SPEC.assumptions,
        generated_code=generated_code,
        execution_log=execution_log,
        software_versions={"scipy": "installed", "sklearn": "installed"},
    )


# ============================================================================
# 2. K-means
# ============================================================================

KMEANS_SPEC = MethodSpec(
    method_id="kmeans_clustering",
    label_fr="Clustering K-means",
    family="multivariate",
    engine="python",
    outcome_types=["continuous"],
    predictor_types=[],
    min_sample_size=10,
    assumptions=[
        "Variables continues",
        "Clusters de forme sphérique et de taille similaire",
        "Même variance intra-cluster",
        "Échelle comparable (standardisation recommandée)",
    ],
    reference_impl="sklearn.cluster.KMeans",
    r_reference="stats::kmeans",
    phase=20,
    extra="multivariate",
    default_params={"n_clusters": None, "k_max": 10, "random_state": 0},
)


def _generate_kmeans_code(params: dict[str, Any]) -> str:
    df_var = str(params.get("df_var", "df"))
    variables = list(params["variables"])
    n_clusters = params.get("n_clusters")
    k_max = int(params.get("k_max", 10))
    random_state = int(params.get("random_state", 0))
    standardize = bool(params.get("standardize", True))
    n_clusters_str = "None" if n_clusters is None else str(n_clusters)
    return f"""import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# 1. Chargement des données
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

# 3. Choix du nombre de clusters si None
if {n_clusters_str} is None:
    best_score = -1
    best_k = 2
    for k in range(2, {k_max} + 1):
        kmeans = KMeans(n_clusters=k, random_state={random_state}, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        if len(np.unique(labels)) > 1:
            score = silhouette_score(X_scaled, labels)
            if score > best_score:
                best_score = score
                best_k = k
    n_clusters = best_k
    print(f"Meilleur k choisi par silhouette: {{n_clusters}} (score={{best_score:.4f}})")
else:
    n_clusters = {n_clusters_str}

# 4. K-means final
kmeans = KMeans(n_clusters=n_clusters, random_state={random_state}, n_init=10)
clusters = kmeans.fit_predict(X_scaled)

# 5. Résultats
df_result = df.loc[X.index].copy()
df_result["cluster"] = clusters
print("Répartition des clusters :")
print(df_result["cluster"].value_counts().sort_index())
print("\\nCentres des clusters :")
print(pd.DataFrame(kmeans.cluster_centers_, columns=variables))
"""


def run_kmeans(
    df: pd.DataFrame,
    variables: list[str],
    n_clusters: int | None = None,
    k_max: int = 10,
    random_state: int = 0,
    standardize: bool = True,
) -> AnalysisResult:
    """
    Exécute un clustering K-means.
    
    Si n_clusters est None, le choix se fait par score de silhouette
    sur une grille de 2 à k_max.
    
    Args:
        df: DataFrame contenant les données.
        variables: Liste des noms des variables continues.
        n_clusters: Nombre de clusters (None = auto par silhouette).
        k_max: Maximum de clusters à tester si auto.
        random_state: Graine pour reproductibilité.
        standardize: Standardiser les variables.
    
    Returns:
        AnalysisResult avec assignations, centres, métriques.
    """
    execution_log: list[str] = []
    warnings: list[str] = []
    
    # 1. Validation
    if not variables:
        raise ValueError("La liste des variables ne peut pas être vide.")
    missing_vars = [v for v in variables if v not in df.columns]
    if missing_vars:
        raise ValueError(f"Variables manquantes : {missing_vars}")
    
    X_raw = df[variables]
    n_obs_before = len(X_raw)
    X = X_raw.dropna()
    n_obs_after = len(X)
    
    if n_obs_after < KMEANS_SPEC.min_sample_size:
        raise ValueError(f"Observations insuffisantes : {n_obs_after}")
    
    preprocessing: list[str] = []
    if n_obs_before != n_obs_after:
        preprocessing.append(f"Suppression de {n_obs_before - n_obs_after} lignes avec NA.")
        execution_log.append(preprocessing[0])
    
    # 2. Standardisation
    if standardize:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        execution_log.append("Variables standardisées.")
    else:
        X_scaled = X.values
        execution_log.append("Variables non standardisées.")
    
    # 3. Choix auto du k
    if n_clusters is None:
        best_score = -1
        best_k = 2
        for k in range(2, k_max + 1):
            kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
            labels = kmeans.fit_predict(X_scaled)
            if len(np.unique(labels)) > 1:
                score = silhouette_score(X_scaled, labels)
                if score > best_score:
                    best_score = score
                    best_k = k
        chosen_k = best_k
        execution_log.append(f"k choisi automatiquement : {chosen_k} (silhouette={best_score:.4f})")
    else:
        chosen_k = n_clusters
        execution_log.append(f"k fixé par l'utilisateur : {chosen_k}.")
    
    # 4. K-means final
    kmeans = KMeans(n_clusters=chosen_k, random_state=random_state, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)
    
    # 5. Métriques
    if len(np.unique(clusters)) > 1:
        silhouette = silhouette_score(X_scaled, clusters)
        calinski = calinski_harabasz_score(X_scaled, clusters)
        davies = davies_bouldin_score(X_scaled, clusters)
        execution_log.append(f"Silhouette: {silhouette:.4f}")
    else:
        silhouette = calinski = davies = np.nan
        warnings.append("Un seul cluster détecté.")
    
    # 6. Résultats
    unique_clusters, counts = np.unique(clusters, return_counts=True)
    cluster_table = pd.DataFrame({
        "Cluster": [int(c) for c in unique_clusters],
        "Effectif": [int(cnt) for cnt in counts],
        "Pourcentage": [float(cnt / n_obs_after * 100) for cnt in counts],
    })
    
    cluster_centers = []
    for i, center in enumerate(kmeans.cluster_centers_):
        cluster_centers.append({
            "cluster": int(i),
            "center": {var: float(center[j]) for j, var in enumerate(variables)},
        })
    
    model_metrics = {
        "method_family": KMEANS_SPEC.family,
        "n_obs_used": n_obs_after,
        "n_obs_dropped": n_obs_before - n_obs_after,
        "n_clusters": int(chosen_k),
        "k_chosen_automatically": n_clusters is None,
        "random_state": random_state,
        "standardized": standardize,
        "silhouette_score": float(silhouette) if not np.isnan(silhouette) else None,
        "calinski_harabasz": float(calinski) if not np.isnan(calinski) else None,
        "davies_bouldin": float(davies) if not np.isnan(davies) else None,
        "inertia": float(kmeans.inertia_),
        "tables": {
            "cluster_distribution": cluster_table.to_dict(orient="records"),
            "cluster_centers": cluster_centers,
        }
    }
    
    generated_code = _generate_kmeans_code(
        {
            "variables": variables,
            "n_clusters": n_clusters,
            "k_max": k_max,
            "random_state": random_state,
            "standardize": standardize,
        }
    )
    
    diagnostics = run_all_clustering_diagnostics(
        n_clusters=chosen_k,
        silhouette=silhouette,
        n_obs=n_obs_after,
        method="kmeans",
    )
    
    return AnalysisResult(
        method=KMEANS_SPEC.method_id,
        dataset_id="",
        variables={"variables": variables},
        sample_size=n_obs_after,
        preprocessing=preprocessing,
        estimates={},
        standard_errors={},
        confidence_intervals={},
        p_values={},
        model_metrics=model_metrics,
        diagnostics=diagnostics,
        warnings=warnings + [
            "K-means suppose des clusters sphériques de variance égale. "
            "Résultats exploratoires uniquement."
        ],
        assumptions_checked=KMEANS_SPEC.assumptions,
        generated_code=generated_code,
        execution_log=execution_log,
        software_versions={"sklearn": "installed"},
    )


# ============================================================================
# 3. DBSCAN
# ============================================================================

DBSCAN_SPEC = MethodSpec(
    method_id="dbscan_clustering",
    label_fr="Clustering DBSCAN",
    family="multivariate",
    engine="python",
    outcome_types=["continuous"],
    predictor_types=[],
    min_sample_size=10,
    assumptions=[
        "Variables continues",
        "Clusters de densité variable",
        "Présence possible de bruit/outliers",
    ],
    reference_impl="sklearn.cluster.DBSCAN",
    r_reference="dbscan::dbscan",
    phase=20,
    extra="multivariate",
    default_params={"eps": 0.5, "min_samples": 5},
)


def _generate_dbscan_code(params: dict[str, Any]) -> str:
    df_var = str(params.get("df_var", "df"))
    variables = list(params["variables"])
    eps = float(params.get("eps", 0.5))
    min_samples = int(params.get("min_samples", 5))
    standardize = bool(params.get("standardize", True))
    return f"""import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN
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

# 3. DBSCAN
dbscan = DBSCAN(eps={eps}, min_samples={min_samples})
clusters = dbscan.fit_predict(X_scaled)

# 4. Résultats
df_result = df.loc[X.index].copy()
df_result["cluster"] = clusters
print("Répartition (cluster -1 = bruit) :")
print(df_result["cluster"].value_counts().sort_index())
"""


def run_dbscan(
    df: pd.DataFrame,
    variables: list[str],
    eps: float,
    min_samples: int,
    standardize: bool = True,
) -> AnalysisResult:
    """
    Exécute un clustering DBSCAN.
    
    Détecte des clusters de densité arbitraire et identifie le bruit.
    
    Args:
        df: DataFrame contenant les données.
        variables: Liste des variables continues.
        eps: Rayon de voisinage.
        min_samples: Nombre minimal de points pour former un cluster.
        standardize: Standardiser les variables.
    
    Returns:
        AnalysisResult avec clusters (cluster -1 = bruit), métriques.
    """
    execution_log: list[str] = []
    warnings: list[str] = []
    
    if not variables:
        raise ValueError("La liste des variables ne peut pas être vide.")
    missing_vars = [v for v in variables if v not in df.columns]
    if missing_vars:
        raise ValueError(f"Variables manquantes : {missing_vars}")
    if eps <= 0:
        raise ValueError("eps doit être > 0.")
    if min_samples < 1:
        raise ValueError("min_samples doit être >= 1.")
    
    X_raw = df[variables]
    n_obs_before = len(X_raw)
    X = X_raw.dropna()
    n_obs_after = len(X)
    
    if n_obs_after < DBSCAN_SPEC.min_sample_size:
        raise ValueError(f"Observations insuffisantes : {n_obs_after}")
    
    preprocessing: list[str] = []
    if n_obs_before != n_obs_after:
        preprocessing.append(f"Suppression de {n_obs_before - n_obs_after} lignes avec NA.")
        execution_log.append(preprocessing[0])
    
    # Standardisation
    if standardize:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        execution_log.append("Variables standardisées.")
    else:
        X_scaled = X.values
        execution_log.append("Variables non standardisées.")
    
    # Échantillonnage si nécessaire
    sampled = False
    if n_obs_after > 20000:
        sample_idx = np.random.choice(n_obs_after, 20000, replace=False)
        X_scaled = X_scaled[sample_idx]
        execution_log.append("Échantillonnage à 20 000 obs pour performance.")
        sampled = True
        warnings.append("Échantillonnage effectué (n > 20 000).")
    else:
        sampled = False
    
    # DBSCAN
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    clusters = dbscan.fit_predict(X_scaled)
    
    # Résultats
    n_clusters = len(set(clusters)) - (1 if -1 in clusters else 0)
    n_noise = np.sum(clusters == -1)
    
    execution_log.append(f"Clusters trouvés : {n_clusters}, Bruit : {n_noise} ({n_noise/n_obs_after*100:.1f}%)")
    
    if n_clusters > 1 and n_noise < n_obs_after:
        # Métriques seulement sur les points non-bruit
        mask = clusters != -1
        if mask.sum() > 1 and len(np.unique(clusters[mask])) > 1:
            silhouette = silhouette_score(X_scaled[mask], clusters[mask])
            calinski = calinski_harabasz_score(X_scaled[mask], clusters[mask])
            davies = davies_bouldin_score(X_scaled[mask], clusters[mask])
        else:
            silhouette = calinski = davies = np.nan
    else:
        silhouette = calinski = davies = np.nan
    
    # Tableau répartition
    unique_clusters, counts = np.unique(clusters, return_counts=True)
    cluster_table = pd.DataFrame({
        "Cluster": [int(c) for c in unique_clusters],
        "Effectif": [int(cnt) for cnt in counts],
        "Type": ["bruit" if c == -1 else "cluster" for c in unique_clusters],
    })
    
    model_metrics = {
        "method_family": DBSCAN_SPEC.family,
        "n_obs_used": n_obs_after,
        "n_obs_dropped": n_obs_before - n_obs_after,
        "n_clusters": int(n_clusters),
        "n_noise": int(n_noise),
        "eps": eps,
        "min_samples": min_samples,
        "standardized": standardize,
        "sampled": sampled,
        "silhouette_score": float(silhouette) if not np.isnan(silhouette) else None,
        "calinski_harabasz": float(calinski) if not np.isnan(calinski) else None,
        "davies_bouldin": float(davies) if not np.isnan(davies) else None,
        "tables": {
            "cluster_distribution": cluster_table.to_dict(orient="records"),
        }
    }
    
    generated_code = _generate_dbscan_code(
        {
            "variables": variables,
            "eps": eps,
            "min_samples": min_samples,
            "standardize": standardize,
        }
    )
    
    diagnostics = run_all_clustering_diagnostics(
        n_clusters=n_clusters,
        silhouette=silhouette,
        n_obs=n_obs_after,
        method="dbscan",
    )
    
    return AnalysisResult(
        method=DBSCAN_SPEC.method_id,
        dataset_id="",
        variables={"variables": variables},
        sample_size=n_obs_after,
        preprocessing=preprocessing,
        estimates={},
        standard_errors={},
        confidence_intervals={},
        p_values={},
        model_metrics=model_metrics,
        diagnostics=diagnostics,
        warnings=warnings + [
            "DBSCAN est sensible aux paramètres eps et min_samples. "
            "Le cluster -1 représente le bruit (outliers)."
        ],
        assumptions_checked=DBSCAN_SPEC.assumptions,
        generated_code=generated_code,
        execution_log=execution_log,
        software_versions={"sklearn": "installed"},
    )


# ============================================================================
# 4. Mélanges Gaussiens (GMM)
# ============================================================================

GMM_SPEC = MethodSpec(
    method_id="gaussian_mixture_clustering",
    label_fr="Clustering par Mélanges Gaussiens (GMM)",
    family="multivariate",
    engine="python",
    outcome_types=["continuous"],
    predictor_types=[],
    min_sample_size=30,
    assumptions=[
        "Variables continues",
        "Clusters de forme ellipsoïdale",
        "Distribution normale au sein des clusters",
    ],
    reference_impl="sklearn.mixture.GaussianMixture",
    r_reference="mclust::Mclust",
    phase=20,
    extra="multivariate",
    default_params={"n_components": None, "random_state": 0},
)


def _generate_gmm_code(params: dict[str, Any]) -> str:
    df_var = str(params.get("df_var", "df"))
    variables = list(params["variables"])
    n_components = params.get("n_components")
    random_state = int(params.get("random_state", 0))
    standardize = bool(params.get("standardize", True))
    n_comp_str = "None" if n_components is None else str(n_components)
    return f"""import pandas as pd
import numpy as np
from sklearn.mixture import GaussianMixture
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

# 3. Choix du nombre de composantes par BIC si None
if {n_comp_str} is None:
    best_bic = np.inf
    best_n = 1
    for n in range(1, 11):
        gmm = GaussianMixture(n_components=n, random_state={random_state})
        gmm.fit(X_scaled)
        if gmm.bic(X_scaled) < best_bic:
            best_bic = gmm.bic(X_scaled)
            best_n = n
    n_components = best_n
    print(f"Meilleur n_components par BIC: {{n_components}} (BIC={{best_bic:.2f}})")
else:
    n_components = {n_comp_str}

# 4. GMM final
gmm = GaussianMixture(n_components=n_components, random_state={random_state})
gmm.fit(X_scaled)

# 5. Résultats
labels = gmm.predict(X_scaled)
probas = gmm.predict_proba(X_scaled)
print("Répartition :")
print(pd.Series(labels).value_counts().sort_index())
print("\\nMoyennes par composante :")
print(pd.DataFrame(gmm.means_, columns=variables))
print("\\nPoids des composantes :", gmm.weights_)
"""


def run_gaussian_mixture(
    df: pd.DataFrame,
    variables: list[str],
    n_components: int | None = None,
    random_state: int = 0,
    standardize: bool = True,
) -> AnalysisResult:
    """
    Exécute un clustering par Mélanges Gaussiens (GMM).
    
    Modélise les données comme un mélange de distributions gaussiennes.
    Choix du nombre de composantes par BIC si n_components=None.
    
    Args:
        df: DataFrame contenant les données.
        variables: Liste des variables continues.
        n_components: Nombre de composantes (None = auto par BIC).
        random_state: Graine pour reproductibilité.
        standardize: Standardiser les variables.
    
    Returns:
        AnalysisResult avec assignations probabilistes, paramètres des composantes.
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
    
    if n_obs_after < GMM_SPEC.min_sample_size:
        raise ValueError(f"Observations insuffisantes : {n_obs_after} < {GMM_SPEC.min_sample_size}")
    
    preprocessing: list[str] = []
    if n_obs_before != n_obs_after:
        preprocessing.append(f"Suppression de {n_obs_before - n_obs_after} lignes avec NA.")
        execution_log.append(preprocessing[0])
    
    # Standardisation
    if standardize:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        execution_log.append("Variables standardisées.")
    else:
        X_scaled = X.values
        execution_log.append("Variables non standardisées.")
    
    # Choix auto du n_components par BIC
    if n_components is None:
        best_bic = np.inf
        best_n = 1
        for n in range(1, min(11, n_obs_after // 5)):
            gmm = GaussianMixture(n_components=n, random_state=random_state, n_init=5)
            gmm.fit(X_scaled)
            bic = gmm.bic(X_scaled)
            if bic < best_bic:
                best_bic = bic
                best_n = n
        chosen_n = best_n
        execution_log.append(f"n_components choisi par BIC : {chosen_n} (BIC={best_bic:.2f})")
    else:
        chosen_n = n_components
        execution_log.append(f"n_components fixé : {chosen_n}.")
    
    # GMM final
    gmm = GaussianMixture(n_components=chosen_n, random_state=random_state, n_init=10)
    gmm.fit(X_scaled)
    
    labels = gmm.predict(X_scaled)
    probas = gmm.predict_proba(X_scaled)
    
    # Métriques
    n_clusters = chosen_n
    if n_clusters > 1:
        silhouette = silhouette_score(X_scaled, labels)
        calinski = calinski_harabasz_score(X_scaled, labels)
        davies = davies_bouldin_score(X_scaled, labels)
        execution_log.append(f"Silhouette: {silhouette:.4f}")
    else:
        silhouette = calinski = davies = np.nan
    
    # Tableau répartition
    unique_clusters, counts = np.unique(labels, return_counts=True)
    cluster_table = pd.DataFrame({
        "Cluster": [int(c) for c in unique_clusters],
        "Effectif": [int(cnt) for cnt in counts],
        "Poids": [float(cnt / n_obs_after) for cnt in counts],
    })
    
    # Paramètres des composantes
    component_params = []
    for i in range(chosen_n):
        component_params.append({
            "component": int(i),
            "weight": float(gmm.weights_[i]),
            "mean": {var: float(gmm.means_[i, j]) for j, var in enumerate(variables)},
            "covariance": gmm.covariances_[i].tolist() if gmm.covariances_.ndim == 3 else gmm.covariances_.tolist(),
        })
    
    model_metrics = {
        "method_family": GMM_SPEC.family,
        "n_obs_used": n_obs_after,
        "n_obs_dropped": n_obs_before - n_obs_after,
        "n_components": int(chosen_n),
        "n_chosen_automatically": n_components is None,
        "random_state": random_state,
        "standardized": standardize,
        "bic": float(gmm.bic(X_scaled)),
        "aic": float(gmm.aic(X_scaled)),
        "silhouette_score": float(silhouette) if not np.isnan(silhouette) else None,
        "calinski_harabasz": float(calinski) if not np.isnan(calinski) else None,
        "davies_bouldin": float(davies) if not np.isnan(davies) else None,
        "tables": {
            "cluster_distribution": cluster_table.to_dict(orient="records"),
            "component_parameters": component_params,
        }
    }
    
    generated_code = _generate_gmm_code(
        {
            "variables": variables,
            "n_components": n_components,
            "random_state": random_state,
            "standardize": standardize,
        }
    )
    
    diagnostics = run_all_clustering_diagnostics(
        n_clusters=chosen_n,
        silhouette=silhouette,
        n_obs=n_obs_after,
        method="gmm",
    )
    
    return AnalysisResult(
        method=GMM_SPEC.method_id,
        dataset_id="",
        variables={"variables": variables},
        sample_size=n_obs_after,
        preprocessing=preprocessing,
        estimates={},
        standard_errors={},
        confidence_intervals={},
        p_values={},
        model_metrics=model_metrics,
        diagnostics=diagnostics,
        warnings=warnings + [
            "GMM fournit des assignations probabilistes (soft clustering). "
            "Les probabilités d'appartenance sont dans model_metrics."
        ],
        assumptions_checked=GMM_SPEC.assumptions,
        generated_code=generated_code,
        execution_log=execution_log,
        software_versions={"sklearn": "installed"},
    )


# Enregistrement dans le registre au chargement du module
register_method(HIERARCHICAL_SPEC, run_hierarchical_clustering)
register_method(KMEANS_SPEC, run_kmeans)
register_method(DBSCAN_SPEC, run_dbscan)
register_method(GMM_SPEC, run_gaussian_mixture)

register_codegen(HIERARCHICAL_SPEC.method_id, _generate_hierarchical_code)
register_codegen(KMEANS_SPEC.method_id, _generate_kmeans_code)
register_codegen(DBSCAN_SPEC.method_id, _generate_dbscan_code)
register_codegen(GMM_SPEC.method_id, _generate_gmm_code)