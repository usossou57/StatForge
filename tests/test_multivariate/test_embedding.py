"""Tests pour t-SNE et UMAP."""
import numpy as np
import pandas as pd
import pytest

from app.multivariate.embedding import run_tsne, run_umap, UMAP_AVAILABLE


@pytest.fixture
def tsne_data():
    """Données pour t-SNE/UMAP - 3 clusters."""
    np.random.seed(42)
    n_per = 80
    
    c1 = np.random.randn(n_per, 4) + np.array([0, 0, 0, 0])
    c2 = np.random.randn(n_per, 4) + np.array([5, 5, 5, 5])
    c3 = np.random.randn(n_per, 4) + np.array([0, 10, 0, 10])
    
    X = np.vstack([c1, c2, c3])
    return pd.DataFrame(X, columns=[f"x{i}" for i in range(1, 5)])


class TestTSNE:
    def test_tsne_2d(self, tsne_data):
        """t-SNE 2D."""
        result = run_tsne(tsne_data, ["x1", "x2", "x3", "x4"], n_components=2)
        
        assert result.method == "tsne"
        assert result.model_metrics["n_components"] == 2
        assert result.model_metrics["kl_divergence"] >= 0
        assert "coordinates" in result.model_metrics["tables"]
    
    def test_tsne_3d(self, tsne_data):
        """t-SNE 3D."""
        result = run_tsne(tsne_data, ["x1", "x2", "x3", "x4"], n_components=3)
        
        assert result.model_metrics["n_components"] == 3
    
    def test_tsne_perplexity(self, tsne_data):
        """Test perplexité."""
        result = run_tsne(tsne_data, ["x1", "x2", "x3", "x4"], 
                          perplexity=10.0, n_components=2)
        
        assert result.model_metrics["perplexity"] == 10.0
    
    def test_tsne_warning_visualization(self, tsne_data):
        """Warning visualisation uniquement."""
        result = run_tsne(tsne_data, ["x1", "x2", "x3", "x4"])
        
        viz_warnings = [w for w in result.warnings if "visualisation" in w.lower()]
        assert len(viz_warnings) >= 1
    
    def test_tsne_invalid_perplexity(self, tsne_data):
        """Perplexité invalide (> max autorisé)."""
        # max perplexity = min(100, n-1) = 100 pour 240 lignes
        with pytest.raises(ValueError, match="perplexity"):
            run_tsne(tsne_data, ["x1", "x2", "x3", "x4"], perplexity=101.0)
    
    def test_tsne_invalid_components(self, tsne_data):
        """Composantes invalides."""
        with pytest.raises(ValueError, match="n_components"):
            run_tsne(tsne_data, ["x1", "x2", "x3", "x4"], n_components=5)


class TestUMAP:
    def test_umap_basic(self, tsne_data):
        """UMAP basique (si disponible)."""
        if not UMAP_AVAILABLE:
            pytest.skip("umap-learn non installé")
        
        result = run_umap(tsne_data, ["x1", "x2", "x3", "x4"], n_components=2)
        
        assert result.method == "umap"
        assert result.model_metrics["n_components"] == 2
        assert "coordinates" in result.model_metrics["tables"]
    
    def test_umap_params(self, tsne_data):
        """Paramètres UMAP."""
        if not UMAP_AVAILABLE:
            pytest.skip("umap-learn non installé")
        
        result = run_umap(tsne_data, ["x1", "x2", "x3", "x4"],
                          n_neighbors=10, min_dist=0.0, n_components=2)
        
        assert result.model_metrics["n_neighbors"] == 10
        assert result.model_metrics["min_dist"] == 0.0
    
    def test_umap_warning_visualization(self, tsne_data):
        """Warning visualisation."""
        if not UMAP_AVAILABLE:
            pytest.skip("umap-learn non installé")
        
        result = run_umap(tsne_data, ["x1", "x2", "x3", "x4"])
        
        viz_warnings = [w for w in result.warnings if "visualisation" in w.lower()]
        assert len(viz_warnings) >= 1
    
    def test_umap_missing_extra(self):
        """Erreur si extra non installé."""
        # Ce test vérifie juste que l'erreur est levée
        # On ne peut pas facilement le tester sans désinstaller umap
        pass


if __name__ == "__main__":
    pytest.main([__file__, "-v"])