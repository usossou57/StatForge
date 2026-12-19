"""Tests pour les méthodes de clustering."""
import numpy as np
import pandas as pd
import pytest

from app.multivariate.clustering import (
    run_hierarchical_clustering,
    run_kmeans,
    run_dbscan,
    run_gaussian_mixture,
)


@pytest.fixture
def clustering_data():
    """Données avec 3 clusters bien séparés."""
    np.random.seed(42)
    n = 150
    
    # Cluster 1
    c1 = np.random.randn(n // 3, 2) + np.array([0, 0])
    # Cluster 2
    c2 = np.random.randn(n // 3, 2) + np.array([5, 5])
    # Cluster 3
    c3 = np.random.randn(n // 3, 2) + np.array([0, 10])
    
    X = np.vstack([c1, c2, c3])
    return pd.DataFrame(X, columns=["x", "y"])


@pytest.fixture
def noisy_data():
    """Données avec bruit pour DBSCAN."""
    np.random.seed(42)
    n = 200
    # 2 clusters + bruit
    c1 = np.random.randn(80, 2) + np.array([0, 0])
    c2 = np.random.randn(80, 2) + np.array([5, 0])
    noise = np.random.uniform(-10, 15, (40, 2))
    
    X = np.vstack([c1, c2, noise])
    return pd.DataFrame(X, columns=["x", "y"])


class TestHierarchicalClustering:
    def test_fit_fixed_k(self, clustering_data):
        """Clustering hiérarchique avec k fixé."""
        result = run_hierarchical_clustering(clustering_data, ["x", "y"], n_clusters=3)
        
        assert result.method == "hierarchical_clustering"
        assert result.model_metrics["n_clusters"] == 3
        assert "cluster_distribution" in result.model_metrics["tables"]
        assert "cluster_centers" in result.model_metrics["tables"]
    
    def test_fit_ward_linkage(self, clustering_data):
        """Test méthode Ward (requiert euclidean)."""
        result = run_hierarchical_clustering(
            clustering_data, ["x", "y"], n_clusters=3, linkage_method="ward"
        )
        
        assert result.model_metrics["linkage_method"] == "ward"
        assert result.model_metrics["metric"] == "euclidean"
    
    def test_complete_linkage(self, clustering_data):
        """Test liaison complète."""
        result = run_hierarchical_clustering(
            clustering_data, ["x", "y"], n_clusters=3, linkage_method="complete"
        )
        
        assert result.model_metrics["linkage_method"] == "complete"
    
    def test_silhouette_score(self, clustering_data):
        """Vérification score de silhouette."""
        result = run_hierarchical_clustering(clustering_data, ["x", "y"], n_clusters=3)
        
        sil = result.model_metrics["silhouette_score"]
        assert sil is not None
        assert sil > 0.5  # Clusters bien séparés
    
    def test_single_cluster_raises(self):
        """n_clusters=1 doit lever une ValueError."""
        np.random.seed(42)
        df = pd.DataFrame({"x": np.random.randn(50), "y": np.random.randn(50)})
        
        with pytest.raises(ValueError, match="clusters doit être >= 2"):
            run_hierarchical_clustering(df, ["x", "y"], n_clusters=1)


class TestKMeans:
    def test_fit_fixed_k(self, clustering_data):
        """K-means avec k fixé."""
        result = run_kmeans(clustering_data, ["x", "y"], n_clusters=3)
        
        assert result.method == "kmeans_clustering"
        assert result.model_metrics["n_clusters"] == 3
        assert "cluster_distribution" in result.model_metrics["tables"]
        assert result.model_metrics["inertia"] > 0
    
    def test_auto_k_by_silhouette(self, clustering_data):
        """Choix auto de k par silhouette."""
        result = run_kmeans(clustering_data, ["x", "y"], n_clusters=None, k_max=6)
        
        assert result.model_metrics["k_chosen_automatically"] is True
        assert 2 <= result.model_metrics["n_clusters"] <= 6
    
    def test_silhouette(self, clustering_data):
        """Score de silhouette."""
        result = run_kmeans(clustering_data, ["x", "y"], n_clusters=3)
        
        sil = result.model_metrics["silhouette_score"]
        assert sil is not None
        assert sil > 0.5


class TestDBSCAN:
    def test_fit_with_noise(self, noisy_data):
        """DBSCAN avec identification du bruit."""
        result = run_dbscan(noisy_data, ["x", "y"], eps=1.0, min_samples=5)
        
        assert result.method == "dbscan_clustering"
        assert result.model_metrics["n_clusters"] >= 1
        assert result.model_metrics["n_noise"] > 0
        
        # Cluster -1 = bruit
        dist = result.model_metrics["tables"]["cluster_distribution"]
        noise_row = [r for r in dist if r["Type"] == "bruit"]
        assert len(noise_row) == 1
        assert noise_row[0]["Effectif"] > 0
    
    def test_no_clusters(self):
        """Cas sans clusters (tout bruit)."""
        np.random.seed(42)
        df = pd.DataFrame({"x": np.random.randn(100), "y": np.random.randn(100)})
        
        result = run_dbscan(df, ["x", "y"], eps=0.1, min_samples=10)
        
        # Pas de clusters trouvés
        assert result.model_metrics["n_clusters"] == 0


class TestGaussianMixture:
    def test_fit_fixed_components(self, clustering_data):
        """GMM avec n_components fixé."""
        result = run_gaussian_mixture(clustering_data, ["x", "y"], n_components=3)
        
        assert result.method == "gaussian_mixture_clustering"
        assert result.model_metrics["n_components"] == 3
        assert "component_parameters" in result.model_metrics["tables"]
    
    def test_auto_bic(self, clustering_data):
        """Choix auto par BIC."""
        result = run_gaussian_mixture(clustering_data, ["x", "y"], n_components=None)
        
        assert result.model_metrics["n_chosen_automatically"] is True
        assert 1 <= result.model_metrics["n_components"] <= 10
    
    def test_bic_aic(self, clustering_data):
        """Vérification BIC/AIC."""
        result = run_gaussian_mixture(clustering_data, ["x", "y"], n_components=3)
        
        assert "bic" in result.model_metrics
        assert "aic" in result.model_metrics
        assert result.model_metrics["bic"] < np.inf
    
    def test_probas(self, clustering_data):
        """Probabilités d'appartenance."""
        result = run_gaussian_mixture(clustering_data, ["x", "y"], n_components=3)
        
        # Vérifier que les clusters sont assignés
        cluster_dist = result.model_metrics["tables"]["cluster_distribution"]
        cluster_ids = [d["Cluster"] for d in cluster_dist]
        assert len(set(cluster_ids)) == 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])