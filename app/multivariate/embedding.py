"""t-SNE et UMAP pour visualisation V2.
Implémente : t-SNE (scikit-learn), UMAP (umap-learn).
"""
from __future__ import annotations

import logging
import platform
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from app.diagnostics.checks_multivariate import run_all_embedding_diagnostics
from app.results.codegen import register_codegen
from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, register_method

# Import UMAP de manière paresseuse (extra optionnel)
try:
    import umap
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False

logger = logging.getLogger(__name__)

# ============================================================================
# 1. t-SNE (t-Distributed Stochastic Neighbor Embedding)
# ============================================================================

TSNE_SPEC = MethodSpec(
    method_id="tsne",
    label_fr="t-SNE (Visualisation)",
    family="multivariate",
    engine="python",
    outcome_types=["continuous"],
    predictor_types=[],
    min_sample_size=50,
    assumptions=[
        "Variables continues",
        "Préservation des voisinages locaux",
    ],
    reference_impl="sklearn.manifold.TSNE",
    r_reference="Rtsne::Rtsne",
    phase=20,
    extra="multivariate",  # UMAP nécessite umap-learn, t-SNE dans sklearn
    default_params={"n_components": 2, "perplexity": 30.0, "learning_rate": "auto"},
)


def _generate_tsne_code(params: dict[str, Any]) -> str:
    df_var = str(params.get("df_var", "df"))
    variables = list(params["variables"])
    n_components = int(params.get("n_components", 2))
    perplexity = float(params.get("perplexity", 30.0))
    learning_rate = params.get("learning_rate", "auto")
    standardize = bool(params.get("standardize", True))
    return f"""import pandas as pd
import numpy as np
from sklearn.manifold import TSNE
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

# 3. t-SNE
tsne = TSNE(
    n_components={n_components},
    perplexity={perplexity},
    learning_rate={learning_rate!r},
    random_state=42,
)
embedding = tsne.fit_transform(X_scaled)

# 4. Résultats
print("KL divergence :", tsne.kl_divergence_)
print("Coordonnées t-SNE :")
print(pd.DataFrame(embedding, columns=[f"Dim{{i+1}}" for i in range({n_components})]))
"""


def run_tsne(
    df: pd.DataFrame,
    variables: list[str],
    n_components: int = 2,
    perplexity: float = 30.0,
    learning_rate: Literal["auto"] | float = "auto",
    standardize: bool = True,
) -> AnalysisResult:
    """
    Exécute une réduction de dimension par t-SNE.
    
    Pour visualisation uniquement - ne pas utiliser pour tests d'hypothèse.
    Préserve la structure locale des données.
    
    Args:
        df: DataFrame contenant les données.
        variables: Variables continues à visualiser.
        n_components: Dimension de sortie (2 ou 3 pour visualisation).
        perplexity: Paramètre de perplexité (5-50, typiquement 30).
        learning_rate: Taux d'apprentissage ("auto" ou float).
        standardize: Standardiser les variables.
    
    Returns:
        AnalysisResult avec coordonnées t-SNE, KL divergence.
    """
    execution_log: list[str] = []
    warnings: list[str] = []
    
    if not variables:
        raise ValueError("La liste des variables ne peut pas être vide.")
    missing_vars = [v for v in variables if v not in df.columns]
    if missing_vars:
        raise ValueError(f"Variables manquantes : {missing_vars}")
    
    if n_components not in [2, 3]:
        raise ValueError("n_components doit être 2 ou 3 pour visualisation.")
    if perplexity < 5 or perplexity > min(100, len(df) - 1):
        raise ValueError(f"perplexity doit être entre 5 et {min(100, len(df) - 1)}.")
    
    X_raw = df[variables]
    n_obs_before = len(X_raw)
    X = X_raw.dropna()
    n_obs_after = len(X)
    
    if n_obs_after < TSNE_SPEC.min_sample_size:
        raise ValueError(f"Observations insuffisantes : {n_obs_after} < {TSNE_SPEC.min_sample_size}")
    
    if standardize:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        execution_log.append("Variables standardisées.")
    else:
        X_scaled = X.values
        execution_log.append("Variables non standardisées.")
    
    # Échantillonnage si nécessaire (t-SNE O(n²))
    sampled = False
    if n_obs_after > 10000:
        sample_idx = np.random.choice(n_obs_after, 10000, replace=False)
        X_scaled = X_scaled[sample_idx]
        execution_log.append("Échantillonnage à 10 000 obs pour performance t-SNE.")
        sampled = True
        warnings.append("Échantillonnage effectué (n > 10 000). t-SNE est O(n²).")
    
    # t-SNE
    tsne = TSNE(
        n_components=n_components,
        perplexity=perplexity,
        learning_rate=learning_rate,
        random_state=42,
        init="pca",
    )
    embedding = tsne.fit_transform(X_scaled)
    
    execution_log.append(f"KL divergence : {tsne.kl_divergence_:.4f}")
    
    # Résultats
    coords_df = pd.DataFrame(
        embedding,
        columns=[f"Dim{i+1}" for i in range(n_components)],
    )
    
    model_metrics = {
        "method_family": TSNE_SPEC.family,
        "n_obs_used": n_obs_after,
        "n_obs_dropped": n_obs_before - n_obs_after,
        "n_components": n_components,
        "perplexity": perplexity,
        "learning_rate": str(learning_rate),
        "standardized": standardize,
        "sampled": sampled,
        "kl_divergence": float(tsne.kl_divergence_),
        "tables": {
            "coordinates": coords_df.to_dict(orient="records"),
        }
    }
    
    generated_code = _generate_tsne_code(
        {
            "variables": variables,
            "n_components": n_components,
            "perplexity": perplexity,
            "learning_rate": learning_rate,
            "standardize": standardize,
        }
    )
    
    diagnostics = run_all_embedding_diagnostics(
        method="tsne",
        kl_divergence=tsne.kl_divergence_,
        n_obs=n_obs_after,
    )
    
    return AnalysisResult(
        method=TSNE_SPEC.method_id,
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
            "t-SNE est UNIQUEMENT pour visualisation. "
            "Les distances dans l'espace t-SNE ne sont PAS interprétables. "
            "Ne pas utiliser pour clustering ou tests statistiques."
        ],
        assumptions_checked=TSNE_SPEC.assumptions,
        generated_code=generated_code,
        execution_log=execution_log,
        software_versions={"sklearn": "installed"},
    )


# ============================================================================
# 2. UMAP (Uniform Manifold Approximation and Projection)
# ============================================================================

UMAP_SPEC = MethodSpec(
    method_id="umap",
    label_fr="UMAP (Visualisation)",
    family="multivariate",
    engine="python",
    outcome_types=["continuous"],
    predictor_types=[],
    min_sample_size=50,
    assumptions=[
        "Variables continues",
        "Topologie locale préservée",
        "Méthode plus rapide que t-SNE",
    ],
    reference_impl="umap.UMAP",
    r_reference="umap::umap",
    phase=20,
    extra="embedding",  # Dépendance optionnelle umap-learn
    default_params={"n_components": 2, "n_neighbors": 15, "min_dist": 0.1},
)


def _generate_umap_code(params: dict[str, Any]) -> str:
    df_var = str(params.get("df_var", "df"))
    variables = list(params["variables"])
    n_components = int(params.get("n_components", 2))
    n_neighbors = int(params.get("n_neighbors", 15))
    min_dist = float(params.get("min_dist", 0.1))
    standardize = bool(params.get("standardize", True))
    return f"""import pandas as pd
import numpy as np
import umap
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

# 3. UMAP
reducer = umap.UMAP(
    n_components={n_components},
    n_neighbors={n_neighbors},
    min_dist={min_dist},
    random_state=42,
)
embedding = reducer.fit_transform(X_scaled)

# 4. Résultats
print("Coordonnées UMAP :")
print(pd.DataFrame(embedding, columns=[f"Dim{{i+1}}" for i in range({n_components})]))
"""


def run_umap(
    df: pd.DataFrame,
    variables: list[str],
    n_components: int = 2,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    standardize: bool = True,
) -> AnalysisResult:
    """
    Exécute une réduction de dimension par UMAP.
    
    Pour visualisation uniquement - plus rapide que t-SNE, préserve mieux la structure globale.
    
    Args:
        df: DataFrame contenant les données.
        variables: Variables continues à visualiser.
        n_components: Dimension de sortie (2 ou 3).
        n_neighbors: Taille du voisinage local (typiquement 5-50).
        min_dist: Distance minimale entre points dans l'embedding (0-1).
        standardize: Standardiser les variables.
    
    Returns:
        AnalysisResult avec coordonnées UMAP.
    """
    if not UMAP_AVAILABLE:
        raise RuntimeError(
            "umap-learn n'est pas installé. "
            "Installez-le avec : uv add --optional embedding umap-learn"
        )
    
    import umap
    
    execution_log: list[str] = []
    warnings: list[str] = []
    
    if not variables:
        raise ValueError("La liste des variables ne peut pas être vide.")
    missing_vars = [v for v in variables if v not in df.columns]
    if missing_vars:
        raise ValueError(f"Variables manquantes : {missing_vars}")
    
    if n_components not in [2, 3]:
        raise ValueError("n_components doit être 2 ou 3 pour visualisation.")
    if n_neighbors < 2:
        raise ValueError("n_neighbors doit être >= 2.")
    if not 0 <= min_dist <= 1:
        raise ValueError("min_dist doit être entre 0 et 1.")
    
    X_raw = df[variables]
    n_obs_before = len(X_raw)
    X = X_raw.dropna()
    n_obs_after = len(X)
    
    if n_obs_after < UMAP_SPEC.min_sample_size:
        raise ValueError(f"Observations insuffisantes : {n_obs_after} < {UMAP_SPEC.min_sample_size}")
    
    if standardize:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        execution_log.append("Variables standardisées.")
    else:
        X_scaled = X.values
        execution_log.append("Variables non standardisées.")
    
    # UMAP
    reducer = umap.UMAP(
        n_components=n_components,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=42,
        metric="euclidean",
    )
    embedding = reducer.fit_transform(X_scaled)
    
    execution_log.append(f"UMAP ajusté avec n_neighbors={n_neighbors}, min_dist={min_dist}")
    
    # Résultats
    coords_df = pd.DataFrame(
        embedding,
        columns=[f"Dim{i+1}" for i in range(n_components)],
    )
    
    model_metrics = {
        "method_family": UMAP_SPEC.family,
        "n_obs_used": n_obs_after,
        "n_obs_dropped": n_obs_before - n_obs_after,
        "n_components": n_components,
        "n_neighbors": n_neighbors,
        "min_dist": min_dist,
        "standardized": standardize,
        "tables": {
            "coordinates": coords_df.to_dict(orient="records"),
        }
    }
    
    generated_code = _generate_umap_code(
        {
            "variables": variables,
            "n_components": n_components,
            "n_neighbors": n_neighbors,
            "min_dist": min_dist,
            "standardize": standardize,
        }
    )
    
    diagnostics = run_all_embedding_diagnostics(
        method="umap",
        n_obs=n_obs_after,
    )
    
    return AnalysisResult(
        method=UMAP_SPEC.method_id,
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
            "UMAP est UNIQUEMENT pour visualisation. "
            "Les distances dans l'espace UMAP ne sont PAS interprétables. "
            "Ne pas utiliser pour clustering ou tests statistiques."
        ],
        assumptions_checked=UMAP_SPEC.assumptions,
        generated_code=generated_code,
        execution_log=execution_log,
        software_versions={"umap": "installed"},
    )


# Enregistrement dans le registre au chargement du module
register_method(TSNE_SPEC, run_tsne)
if UMAP_AVAILABLE:
    register_method(UMAP_SPEC, run_umap)

register_codegen(TSNE_SPEC.method_id, _generate_tsne_code)
if UMAP_AVAILABLE:
    register_codegen(UMAP_SPEC.method_id, _generate_umap_code)