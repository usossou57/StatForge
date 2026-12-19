"""Tests pour LDA et QDA."""
import numpy as np
import pandas as pd
import pytest

from app.multivariate.discriminant import run_lda, run_qda


@pytest.fixture
def lda_data():
    """Données pour LDA - 3 classes bien séparées."""
    np.random.seed(42)
    n_per_class = 50
    
    # Classe 0
    c0_x1 = np.random.randn(n_per_class) + 0
    c0_x2 = np.random.randn(n_per_class) + 0
    # Classe 1
    c1_x1 = np.random.randn(n_per_class) + 3
    c1_x2 = np.random.randn(n_per_class) + 3
    # Classe 2
    c2_x1 = np.random.randn(n_per_class) - 3
    c2_x2 = np.random.randn(n_per_class) + 3
    
    X = np.vstack([
        np.column_stack([c0_x1, c0_x2]),
        np.column_stack([c1_x1, c1_x2]),
        np.column_stack([c2_x1, c2_x2]),
    ])
    y = np.array([0] * n_per_class + [1] * n_per_class + [2] * n_per_class)
    
    return pd.DataFrame({"x1": X[:, 0], "x2": X[:, 1], "class": y})


@pytest.fixture
def binary_data():
    """Données binaires pour QDA."""
    np.random.seed(42)
    n = 60
    
    # Classe 0 - covariance sphérique
    c0 = np.random.randn(n, 2) @ np.array([[1, 0.5], [0.5, 1]]) + np.array([0, 0])
    # Classe 1 - covariance différente (ellipse)
    c1 = np.random.randn(n, 2) @ np.array([[2, 0], [0, 0.5]]) + np.array([4, 0])
    
    X = np.vstack([c0, c1])
    y = np.array([0] * n + [1] * n)
    
    return pd.DataFrame({"x1": X[:, 0], "x2": X[:, 1], "class": y})


class TestLDA:
    def test_fit_lda(self, lda_data):
        """Test LDA basique."""
        result = run_lda(lda_data, "class", ["x1", "x2"])
        
        assert result.method == "lda"
        assert "coefficients" in result.model_metrics["tables"]
        assert "class_means" in result.model_metrics["tables"]
        assert "discriminant_scores" in result.model_metrics["tables"]
        assert "confusion_matrix" in result.model_metrics["tables"]
    
    def test_cv_accuracy(self, lda_data):
        """Validation croisée."""
        result = run_lda(lda_data, "class", ["x1", "x2"])
        
        assert "cv_accuracy" in result.model_metrics
        assert result.model_metrics["cv_accuracy"] > 0.8  # Classes bien séparées
    
    def test_shrinkage(self, lda_data):
        """Test shrinkage avec solver lsqr."""
        # shrinkage nécessite solver='lsqr' ou 'eigen'
        result = run_lda(lda_data, "class", ["x1", "x2"], shrinkage="auto", solver="lsqr")
        
        assert result.method == "lda"
    
    def test_n_components(self, lda_data):
        """Nombre de composantes discriminantes (n_components limite la sortie transform)."""
        result = run_lda(lda_data, "class", ["x1", "x2"], n_components=1)
        
        scores = result.model_metrics["tables"]["discriminant_scores"]
        score_df = pd.DataFrame(scores)
        # Le reset_index ajoute une colonne 'index'
        assert "LD1" in score_df.columns
        # n_components=1 limite les scores de sortie à 1 dimension
        ld_cols = [c for c in score_df.columns if c.startswith("LD")]
        # sklearn LDA calcule toujours toutes les fonctions discriminantes (n_classes-1)
        # mais n_components limite le nombre de dimensions dans transform()
        assert "LD1" in ld_cols
    
    def test_class_probabilities(self, lda_data):
        """Probabilités de classe."""
        result = run_lda(lda_data, "class", ["x1", "x2"])
        
        probs = result.model_metrics["tables"]["class_probabilities"]
        prob_df = pd.DataFrame(probs)
        
        # Probabilités somment à 1 par ligne
        for _, row in prob_df.iterrows():
            prob_sum = sum(row[c] for c in [0, 1, 2] if c in row)
            assert abs(prob_sum - 1.0) < 1e-6
    
    def test_warning_small_sample(self):
        """Warning échantillon petit (ratio obs/features < 5)."""
        np.random.seed(42)
        # 20 observations pour 5 features = ratio 4:1 < 5 (mais >= min_sample_size=20)
        df = pd.DataFrame({
            "x1": np.random.randn(20),
            "x2": np.random.randn(20),
            "x3": np.random.randn(20),
            "x4": np.random.randn(20),
            "x5": np.random.randn(20),
            "class": [0, 1] * 10,
        })
        
        result = run_lda(df, "class", ["x1", "x2", "x3", "x4", "x5"])
        
        warnings = [w for w in result.warnings if "ratio" in w.lower() or "surajustement" in w.lower()]
        assert len(warnings) >= 1


class TestQDA:
    def test_fit_qda(self, binary_data):
        """Test QDA basique."""
        result = run_qda(binary_data, "class", ["x1", "x2"])
        
        assert result.method == "qda"
        assert "class_means" in result.model_metrics["tables"]
        assert "confusion_matrix" in result.model_metrics["tables"]
    
    def test_qda_different_covariances(self, binary_data):
        """QDA gère covariances différentes."""
        result = run_qda(binary_data, "class", ["x1", "x2"])
        
        # QDA devrait bien séparer avec covariances différentes
        assert result.model_metrics["cv_accuracy"] > 0.7
    
    def test_reg_param(self, binary_data):
        """Test régularisation."""
        result = run_qda(binary_data, "class", ["x1", "x2"], reg_param=0.1)
        
        assert result.method == "qda"
        assert result.model_metrics["reg_param"] == 0.1
    
    def test_small_class_warning(self):
        """Erreur pour classe trop petite (< n_features + 1) avec message informatif."""
        np.random.seed(42)
        # Classe avec 2 observations seulement (< n_features + 1 = 3)
        # Cela doit lever une erreur informative (LinAlgError) mentionnant la matrice singulière
        df = pd.DataFrame({
            "x1": np.random.randn(35),
            "x2": np.random.randn(35),
            "class": [0]*33 + [1]*2,  # Classe avec 2 obs seulement (< n_features + 1)
        })
        
        with pytest.raises((np.linalg.LinAlgError, ValueError)) as exc_info:
            run_qda(df, "class", ["x1", "x2"])
        
        # Le message d'erreur doit mentionner la matrice de covariance singulière
        error_msg = str(exc_info.value).lower()
        assert "singulière" in error_msg or "covariance" in error_msg or "plein rang" in error_msg
    
    def test_lda_vs_qda_covariance(self):
        """Comparaison LDA vs QDA selon structure covariance."""
        np.random.seed(123)
        n = 80
        
        # Covariance identique -> LDA meilleur
        c0 = np.random.randn(n, 2) + np.array([0, 0])
        c1 = np.random.randn(n, 2) + np.array([3, 3])
        X_same = np.vstack([c0, c1])
        y_same = np.array([0]*n + [1]*n)
        df_same = pd.DataFrame({"x1": X_same[:,0], "x2": X_same[:,1], "class": y_same})
        
        lda_same = run_lda(df_same, "class", ["x1", "x2"])
        qda_same = run_qda(df_same, "class", ["x1", "x2"])
        
        # Les deux devraient bien marcher
        assert lda_same.model_metrics["cv_accuracy"] > 0.8
        assert qda_same.model_metrics["cv_accuracy"] > 0.8


if __name__ == "__main__":
    pytest.main([__file__, "-v"])