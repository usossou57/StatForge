"""Diagnostics spécifiques aux méthodes multivariées (Phase 20).
"""
from __future__ import annotations

from typing import Any, Literal

import numpy as np

from app.diagnostics.models import DiagnosticFinding, Severity


# ============================================================================
# 1. Diagnostics EFA
# ============================================================================


def run_all_efa_diagnostics(
    kmo_model: float,
    kmo_per_var: dict[str, float],
    bartlett_p: float,
    loadings: np.ndarray,
    communalities: np.ndarray,
) -> list[DiagnosticFinding]:
    """Exécute tous les diagnostics pour l'AFE."""
    findings: list[DiagnosticFinding] = []
    
    # KMO global
    if kmo_model < 0.5:
        findings.append(
            DiagnosticFinding(
                code="LOW_KMO",
                severity=Severity.CERTAIN_ISSUE,
                message=(
                    f"KMO global très faible ({kmo_model:.3f} < 0.5) : "
                    "les données sont INADAPTÉES à l'analyse factorielle. "
                    "Les corrélations partielles sont trop élevées."
                ),
                details={"kmo_global": kmo_model, "threshold": 0.5},
            )
        )
    elif kmo_model < 0.6:
        findings.append(
            DiagnosticFinding(
                code="LOW_KMO",
                severity=Severity.PROBABLE_ISSUE,
                message=(
                    f"KMO global faible ({kmo_model:.3f} < 0.6) : "
                    "les données sont PEU ADAPTÉES à l'analyse factorielle. "
                    "Envisagez de réduire le nombre de variables ou d'augmenter l'échantillon."
                ),
                details={"kmo_global": kmo_model, "threshold": 0.6},
            )
        )
    elif kmo_model < 0.8:
        findings.append(
            DiagnosticFinding(
                code="LOW_KMO",
                severity=Severity.WARNING,
                message=(
                    f"KMO global modéré ({kmo_model:.3f} < 0.8) : "
                    "l'analyse factorielle est acceptable mais pas optimale."
                ),
                details={"kmo_global": kmo_model, "threshold": 0.8},
            )
        )
    
    # KMO par variable
    low_kmo_vars = {var: val for var, val in kmo_per_var.items() if val < 0.6}
    if low_kmo_vars:
        findings.append(
            DiagnosticFinding(
                code="LOW_KMO",
                severity=Severity.WARNING,
                message=(
                    f"{len(low_kmo_vars)} variable(s) avec KMO < 0.6 : "
                    f"{', '.join(low_kmo_vars.keys())}. "
                    "Ces variables contribuent peu aux facteurs communs."
                ),
                details={"low_kmo_variables": low_kmo_vars},
            )
        )
    
    # Test de Bartlett
    if bartlett_p >= 0.05:
        findings.append(
            DiagnosticFinding(
                code="LOW_KMO",  # Même code que KMO bas
                severity=Severity.PROBABLE_ISSUE,
                message=(
                    f"Test de Bartlett non significatif (p = {bartlett_p:.4f} >= 0.05) : "
                    "la matrice de corrélation pourrait être une matrice identité. "
                    "L'analyse factorielle n'est pas appropriée."
                ),
                details={"bartlett_p_value": bartlett_p},
            )
        )
    
    # Communalités faibles
    if len(communalities) > 0:
        low_comm = np.sum(communalities < 0.4)
        if low_comm > 0:
            findings.append(
                DiagnosticFinding(
                    code="LOW_KMO",
                    severity=Severity.WARNING,
                    message=(
                        f"{low_comm} variable(s) avec communalité < 0.4 : "
                        "ces variables partagent peu de variance avec les facteurs. "
                        "Envisagez de les exclure."
                    ),
                    details={
                        "low_communalities_count": int(low_comm),
                        "communalities": communalities.tolist(),
                    },
                )
            )
    
    # Charges croisées élevées
    if loadings.ndim == 2 and loadings.shape[1] > 1:
        max_cross = np.max(np.abs(loadings)) - np.max(np.abs(loadings), axis=1)
        high_cross = np.sum(max_cross > 0.3)
        if high_cross > 0:
            findings.append(
                DiagnosticFinding(
                    code="LOW_KMO",
                    severity=Severity.INFORMATION,
                    message=(
                        f"{high_cross} variable(s) avec charges croisées élevées (> 0.3) : "
                        "interprétation des facteurs potentiellement ambiguë. "
                        "Envisagez une rotation oblique (promax/oblimin)."
                    ),
                    details={"high_cross_loadings_count": int(high_cross)},
                )
            )
    
    return findings


# ============================================================================
# 2. Diagnostics CA/ACM
# ============================================================================


def run_all_ca_diagnostics(
    contingency: np.ndarray | None = None,
    total_inertia: float | None = None,
    min_freq: int | None = None,
    is_mca: bool = False,
) -> list[DiagnosticFinding]:
    """Exécute les diagnostics pour AFC/ACM."""
    findings: list[DiagnosticFinding] = []
    
    if contingency is not None:
        # Fréquences faibles
        if min_freq is not None and min_freq < 5:
            findings.append(
                DiagnosticFinding(
                    code="LOW_EXPECTED_COUNTS",
                    severity=Severity.PROBABLE_ISSUE,
                    message=(
                        f"Fréquence minimale dans la table : {min_freq} < 5. "
                        "L'AFC peut être instable avec de faibles effectifs. "
                        "Envisagez de regrouper des catégories rares."
                    ),
                    details={"min_frequency": min_freq},
                )
            )
        
        # Inertie totale
        if total_inertia is not None:
            if total_inertia < 0.1:
                findings.append(
                    DiagnosticFinding(
                        code="LOW_EXPECTED_COUNTS",
                        severity=Severity.INFORMATION,
                        message=(
                            f"Inertie totale faible ({total_inertia:.4f}) : "
                            "faible association entre lignes et colonnes."
                        ),
                        details={"total_inertia": float(total_inertia)},
                    )
                )
    
    if is_mca:
        findings.append(
            DiagnosticFinding(
                code="LOW_EXPECTED_COUNTS",
                severity=Severity.INFORMATION,
                message=(
                    "ACM : les axes sont des combinaisons de catégories. "
                    "L'interprétation se fait via les coordonnées des modalités, "
                    "pas comme des variables continues."
                ),
                details={"note": "mca_interpretation"},
            )
        )
    
    return findings


# ============================================================================
# 3. Diagnostics Clustering
# ============================================================================


def run_all_clustering_diagnostics(
    n_clusters: int,
    silhouette: float | None,
    n_obs: int,
    linkage_method: str | None = None,
    method: str = "clustering",
) -> list[DiagnosticFinding]:
    """Exécute les diagnostics pour les méthodes de clustering."""
    findings: list[DiagnosticFinding] = []
    
    # Nombre de clusters
    if n_clusters == 1:
        findings.append(
            DiagnosticFinding(
                code="SMALL_GROUP_SIZE",
                severity=Severity.WARNING,
                message=(
                    "Un seul cluster détecté : le clustering n'a pas séparé les données. "
                    "Vérifiez les paramètres ou la structure des données."
                ),
                details={"n_clusters": n_clusters},
            )
        )
    
    # Silhouette
    if silhouette is not None:
        if silhouette < 0.2:
            findings.append(
                DiagnosticFinding(
                    code="SMALL_GROUP_SIZE",
                    severity=Severity.PROBABLE_ISSUE,
                    message=(
                        f"Score de silhouette très faible ({silhouette:.3f} < 0.2) : "
                        "les clusters ne sont pas bien séparés. "
                        "Le clustering peut ne pas être pertinent."
                    ),
                    details={"silhouette_score": float(silhouette)},
                )
            )
        elif silhouette < 0.5:
            findings.append(
                DiagnosticFinding(
                    code="SMALL_GROUP_SIZE",
                    severity=Severity.WARNING,
                    message=(
                        f"Score de silhouette faible ({silhouette:.3f} < 0.5) : "
                        "séparation des clusters modérée."
                    ),
                    details={"silhouette_score": float(silhouette)},
                )
            )
    
    # Taille d'échantillon
    if n_obs < 50:
        findings.append(
            DiagnosticFinding(
                code="SMALL_GROUP_SIZE",
                severity=Severity.WARNING,
                message=(
                    f"Taille d'échantillon faible (n={n_obs}) pour le clustering. "
                    "Les résultats peuvent être instables."
                ),
                details={"n_obs": n_obs},
            )
        )
    
    # Avertissement général pour clustering
    findings.append(
        DiagnosticFinding(
            code="SMALL_GROUP_SIZE",
            severity=Severity.INFORMATION,
            message=(
                "Le clustering est une méthode exploratoire : "
                "les clusters sont une description des données, "
                "pas une preuve de l'existence de groupes réels."
            ),
            details={"note": "clustering_exploratory"},
        )
    )
    
    return findings


# ============================================================================
# 4. Diagnostics Discriminante (LDA/QDA)
# ============================================================================


def run_all_discriminant_diagnostics(
    n_classes: int,
    n_features: int,
    n_obs: int,
    cv_accuracy: float,
) -> list[DiagnosticFinding]:
    """Exécute les diagnostics pour LDA/QDA."""
    findings: list[DiagnosticFinding] = []
    
    # Ratio observations/prédicteurs
    if n_obs < 5 * n_features:
        findings.append(
            DiagnosticFinding(
                code="SMALL_GROUP_SIZE",
                severity=Severity.WARNING,
                message=(
                    f"Ratio observations/prédicteurs faible (n={n_obs}, p={n_features}). "
                    "Risque de surajustement, surtout pour QDA. "
                    "Envisagez régularisation (shrinkage) ou réduction de dimension."
                ),
                details={"n_obs": n_obs, "n_features": n_features, "ratio": n_obs / n_features},
            )
        )
    
    # Taille par classe
    min_per_class = n_obs // n_classes
    if min_per_class < n_features + 1:
        findings.append(
            DiagnosticFinding(
                code="SMALL_GROUP_SIZE",
                severity=Severity.PROBABLE_ISSUE,
                message=(
                    f"Classe la plus petite estimée à ~{min_per_class} observations "
                    f"pour {n_features} prédicteurs. "
                    "QDA risque d'être instable (matrice de covariance singulière). "
                    "Envisagez LDA ou régularisation."
                ),
                details={"min_per_class": min_per_class, "n_features": n_features},
            )
        )
    
    # Accuracy CV
    if cv_accuracy < 0.6:
        findings.append(
            DiagnosticFinding(
                code="SMALL_GROUP_SIZE",
                severity=Severity.INFORMATION,
                message=(
                    f"Accuracy en validation croisée faible ({cv_accuracy:.2f}). "
                    "Le modèle discriminant peut ne pas séparer correctement les classes."
                ),
                details={"cv_accuracy": cv_accuracy},
            )
        )
    elif cv_accuracy > 0.95:
        findings.append(
            DiagnosticFinding(
                code="SMALL_GROUP_SIZE",
                severity=Severity.WARNING,
                message=(
                    f"Accuracy très élevée ({cv_accuracy:.2f}) : risque de fuite de données "
                    "ou séparation parfaite. Vérifiez les prédicteurs."
                ),
                details={"cv_accuracy": cv_accuracy},
            )
        )
    
    return findings


# ============================================================================
# 5. Diagnostics autres méthodes (MDS, CCA, PLS, ICA, Procrustes)
# ============================================================================


def run_all_other_diagnostics(
    method: str,
    stress: float | None = None,
    n_obs: int | None = None,
    n_components: int | None = None,
    disparity: float | None = None,
) -> list[DiagnosticFinding]:
    """Exécute les diagnostics pour MDS, CCA, PLS, ICA, Procrustes."""
    findings: list[DiagnosticFinding] = []
    
    # Avertissement général pour méthodes exploratoires
    if method in ["mds", "cca", "pls", "ica", "procrustes"]:
        findings.append(
            DiagnosticFinding(
                code="SMALL_GROUP_SIZE",
                severity=Severity.INFORMATION,
                message=(
                    f"{method.upper()} est une méthode exploratoire/descriptive. "
                    "Les résultats ne permettent pas de tests d'hypothèse formels."
                ),
                details={"method": method},
            )
        )
    
    # MDS : stress
    if method == "mds" and stress is not None:
        if stress > 0.2:
            findings.append(
                DiagnosticFinding(
                    code="SMALL_GROUP_SIZE",
                    severity=Severity.PROBABLE_ISSUE,
                    message=(
                        f"Stress de Kruskal élevé ({stress:.3f} > 0.2) : "
                        "l'ajustement MDS est médiocre. "
                        "Augmentez n_components ou vérifiez les dissimilarités."
                    ),
                    details={"stress": stress},
                )
            )
        elif stress > 0.1:
            findings.append(
                DiagnosticFinding(
                    code="SMALL_GROUP_SIZE",
                    severity=Severity.WARNING,
                    message=(
                        f"Stress modéré ({stress:.3f} > 0.1) : "
                        "l'ajustement MDS est acceptable mais perfectible."
                    ),
                    details={"stress": stress},
                )
            )
    
    # Procrustes : disparité
    if method == "procrustes" and disparity is not None:
        if disparity > 0.5:
            findings.append(
                DiagnosticFinding(
                    code="SMALL_GROUP_SIZE",
                    severity=Severity.WARNING,
                    message=(
                        f"Disparité Procrustes élevée ({disparity:.3f}) : "
                        "les configurations sont difficilement alignables."
                    ),
                    details={"disparity": disparity},
                )
            )
    
    # Taille d'échantillon
    if n_obs is not None and n_obs < 30:
        findings.append(
            DiagnosticFinding(
                code="SMALL_GROUP_SIZE",
                severity=Severity.WARNING,
                message=(
                    f"Taille d'échantillon faible (n={n_obs}) pour {method.upper()}. "
                    "Résultats potentiellement instables."
                ),
                details={"n_obs": n_obs, "method": method},
            )
        )
    
    return findings


# ============================================================================
# 6. Diagnostics Embedding (t-SNE, UMAP)
# ============================================================================


def run_all_embedding_diagnostics(
    method: str,
    kl_divergence: float | None = None,
    n_obs: int | None = None,
) -> list[DiagnosticFinding]:
    """Exécute les diagnostics pour t-SNE et UMAP."""
    findings: list[DiagnosticFinding] = []
    
    # Avertissement critique
    findings.append(
        DiagnosticFinding(
            code="SMALL_GROUP_SIZE",
            severity=Severity.CERTAIN_ISSUE,
            message=(
                f"{method.upper()} est UNIQUEMENT pour visualisation. "
                "LES DISTANCES DANS L'ESPACE D'EMBEDDING NE SONT PAS INTERPRÉTABLES. "
                "Ne pas utiliser pour clustering, tests statistiques, ou inférence."
            ),
            details={"method": method, "note": "visualization_only"},
        )
    )
    
    # t-SNE : KL divergence
    if method == "tsne" and kl_divergence is not None:
        if kl_divergence > 5.0:
            findings.append(
                DiagnosticFinding(
                    code="SMALL_GROUP_SIZE",
                    severity=Severity.WARNING,
                    message=(
                        f"Divergence KL élevée ({kl_divergence:.2f}) : "
                        "t-SNE n'a pas bien convergé. "
                        "Essayez d'augmenter perplexity, learning_rate, ou n_iter."
                    ),
                    details={"kl_divergence": kl_divergence},
                )
            )
    
    # Taille d'échantillon
    if n_obs is not None and n_obs < 50:
        findings.append(
            DiagnosticFinding(
                code="SMALL_GROUP_SIZE",
                severity=Severity.WARNING,
                message=(
                    f"Échantillon faible (n={n_obs}) pour {method.upper()}. "
                    "Résultats visuels peu fiables."
                ),
                details={"n_obs": n_obs, "method": method},
            )
        )
    
    return findings