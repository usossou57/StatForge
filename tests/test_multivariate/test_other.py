"""Tests pour MDS, CCA, PLS, ICA, Procrustes."""
import numpy as np
import pandas as pd
import pytest

from app.multivariate.other import (
    run_mds,
    run_cca,
    run_pls_regression,
    run_ica,
    run_procrustes,
)


@pytest.fixture
def mds_data():
    """Données pour MDS."""
    np.random.seed(42)
    # 4 groupes distincts
    c1 = np.random.randn(20, 3) + np.array([0, 0, 0])
    c2 = np.random.randn(20, 3) + np.array([5, 5, 5])
    c3 = np.random.randn(20, 3) + np.array([0, 10, 0])
    c4 = np.random.randn(20, 3) + np.array([10, 0, 10])
    
    X = np.vstack([c1, c2, c3, c4])
    return pd.DataFrame(X, columns=["x1", "x2", "x3"])


@pytest.fixture
def cca_pls_data():
    """Données pour CCA/PLS - deux ensembles de variables corrélés."""
    np.random.seed(42)
    n = 100
    
    # Facteur latent
    f = np.random.randn(n)
    
    # Variables X
    x1 = 0.8 * f + np.random.randn(n) * 0.3
    x2 = 0.7 * f + np.random.randn(n) * 0.4
    x3 = np.random.randn(n)  # Bruit
    
    # Variables Y
    y1 = 0.9 * f + np.random.randn(n) * 0.2
    y2 = 0.6 * f + np.random.randn(n) * 0.5
    y3 = np.random.randn(n)  # Bruit
    
    return pd.DataFrame({
        "x1": x1, "x2": x2, "x3": x3,
        "y1": y1, "y2": y2, "y3": y3,
    })


class TestMDS:
    def test_mds_euclidean(self, mds_data):
        """MDS métrique euclidien."""
        result = run_mds(mds_data, ["x1", "x2", "x3"], n_components=2)
        
        assert result.method == "mds"
        assert result.model_metrics["n_components"] == 2
        assert result.model_metrics["stress"] >= 0
        assert "coordinates" in result.model_metrics["tables"]
    
    def test_mds_nonmetric(self, mds_data):
        """MDS non-métrique."""
        result = run_mds(mds_data, ["x1", "x2", "x3"], n_components=2, metric=False)
        
        assert result.model_metrics["metric"] is False
    
    def test_mds_precomputed(self):
        """MDS avec matrice de dissimilarités pré-calculée."""
        # Matrice de distances
        from scipy.spatial.distance import pdist, squareform
        np.random.seed(42)
        X = np.random.randn(10, 3)
        dist_matrix = squareform(pdist(X))
        
        dist_df = pd.DataFrame(dist_matrix)
        
        result = run_mds(dist_df, variables=None, n_components=2, 
                         dissimilarity="precomputed")
        
        assert result.method == "mds"
        assert result.model_metrics["dissimilarity"] == "precomputed"


class TestCCA:
    def test_cca_basic(self, cca_pls_data):
        """CCA basique."""
        result = run_cca(cca_pls_data, ["x1", "x2", "x3"], ["y1", "y2", "y3"])
        
        assert result.method == "canonical_correlation"
        assert result.model_metrics["n_components"] <= 3
        assert "canonical_correlations" in result.model_metrics["tables"]
        assert "x_weights" in result.model_metrics["tables"]
        assert "y_weights" in result.model_metrics["tables"]
    
    def test_cca_correlations(self, cca_pls_data):
        """Corrélations canoniques > 0."""
        result = run_cca(cca_pls_data, ["x1", "x2"], ["y1", "y2"], n_components=2)
        
        corr = pd.DataFrame(result.model_metrics["tables"]["canonical_correlations"])
        # La première corrélation canonique devrait être forte (facteur latent commun)
        assert corr.iloc[0]["Corrélation canonique"] > 0.7
        # La seconde peut être faible (bruit)
        assert all(corr["Corrélation canonique"] <= 1.0)
    
    def test_cca_n_components(self, cca_pls_data):
        """Nombre de composantes limité."""
        result = run_cca(cca_pls_data, ["x1", "x2", "x3"], ["y1", "y2"], n_components=1)
        
        assert result.model_metrics["n_components"] == 1


class TestPLS:
    def test_pls_basic(self, cca_pls_data):
        """PLS basique."""
        result = run_pls_regression(cca_pls_data, ["x1", "x2", "x3"], ["y1", "y2"])
        
        assert result.method == "pls_regression"
        assert "coefficients" in result.model_metrics["tables"]
        assert "x_scores" in result.model_metrics["tables"]
        assert "y_scores" in result.model_metrics["tables"]
    
    def test_pls_n_components(self, cca_pls_data):
        """Nombre de composantes PLS."""
        # Avec 1 variable Y, max components = 1
        result = run_pls_regression(cca_pls_data, ["x1", "x2", "x3"], ["y1", "y2"], n_components=2)
        
        assert result.model_metrics["n_components"] == 2
    
    def test_pls_metrics(self, cca_pls_data):
        """Métriques PLS."""
        result = run_pls_regression(cca_pls_data, ["x1", "x2", "x3"], ["y1", "y2", "y3"])
        
        assert "mse" in result.model_metrics
        assert "r2" in result.model_metrics
        assert result.model_metrics["r2"] >= 0


class TestICA:
    def test_ica_basic(self, cca_pls_data):
        """ICA basique."""
        result = run_ica(cca_pls_data, ["x1", "x2", "y1", "y2"], n_components=3)
        
        assert result.method == "ica"
        assert result.model_metrics["n_components"] == 3
        assert "independent_components" in result.model_metrics["tables"]
        assert "mixing_matrix" in result.model_metrics["tables"]
    
    def test_ica_auto_components(self, cca_pls_data):
        """ICA avec toutes les composantes."""
        result = run_ica(cca_pls_data, ["x1", "x2", "y1", "y2"], n_components=None)
        
        assert result.model_metrics["n_components"] == 4


class TestProcrustes:
    def test_procrustes_basic(self, cca_pls_data):
        """Procrustes basique."""
        result = run_procrustes(cca_pls_data, ["x1", "x2"], ["y1", "y2"])
        
        assert result.method == "procrustes"
        assert "rotation_matrix" in result.model_metrics["tables"]
        assert result.model_metrics["disparity"] >= 0
        assert result.model_metrics["sum_singular_values"] > 0
    
    def test_procrustes_same_config(self):
        """Procrustes configurations identiques -> disparité 0."""
        np.random.seed(42)
        X = np.random.randn(20, 2)
        df = pd.DataFrame({"x1": X[:, 0], "x2": X[:, 1], "y1": X[:, 0], "y2": X[:, 1]})
        
        result = run_procrustes(df, ["x1", "x2"], ["y1", "y2"])
        
        assert result.model_metrics["disparity"] < 1e-10
        # scale is now sum_singular_values, not a scaling factor
        assert "sum_singular_values" in result.model_metrics
    
    def test_procrustes_different_vars(self):
        """Procrustes avec nombres de variables différents -> erreur."""
        df = pd.DataFrame({"x1": [1,2], "x2": [3,4], "y1": [5,6]})
        
        with pytest.raises(ValueError, match="même nombre"):
            run_procrustes(df, ["x1", "x2"], ["y1"])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])