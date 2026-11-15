"""Tests pour les modèles GEE.
Inclut validation contre R (V2 §6.3, T12).
"""
import numpy as np
import pandas as pd
import pytest

from app.statistics.regression_gee import run_gee_regression


# ============================================================================
# Données de test (graine fixe pour reproductibilité)
# ============================================================================


@pytest.fixture
def longitudinal_data():
    """Données longitudinales pour test GEE.
    
    Structure : 50 sujets, 4 mesures chacun (n=200).
    Modèle marginal : y = 2 + 0.5*x1 + 0.3*x2 + epsilon
    avec corrélation exchangeable intra-sujet (rho ≈ 0.5).
    """
    np.random.seed(42)
    n_subjects = 50
    n_times = 4
    n = n_subjects * n_times
    
    # Identifiants des sujets
    subject_id = np.repeat(np.arange(n_subjects), n_times)
    
    # Variable temps (0, 1, 2, 3)
    time = np.tile(np.arange(n_times), n_subjects)
    
    # Prédicteurs (variant dans le temps)
    x1 = np.random.randn(n)
    x2 = np.random.randn(n)
    
    # Effet aléatoire par sujet (pour générer corrélation intra-sujet)
    u_subject = np.repeat(np.random.randn(n_subjects) * np.sqrt(0.5), n_times)
    
    # Résidus indépendants
    epsilon = np.random.randn(n) * np.sqrt(0.5)
    
    # Variable cible
    y = 2.0 + 0.5 * x1 + 0.3 * x2 + u_subject + epsilon
    
    df = pd.DataFrame({
        "y": y,
        "x1": x1,
        "x2": x2,
        "subject_id": subject_id,
        "time": time,
    })
    
    # Sauvegarder pour validation R
    df.to_csv("validation/data_gee_python.csv", index=False)
    
    return df


# ============================================================================
# Tests GEE
# ============================================================================


class TestGeeRegression:
    def test_gee_gaussian_exchangeable(self, longitudinal_data):
        """Test de base et validation R : structure exchangeable."""
        result = run_gee_regression(
            longitudinal_data, "y", ["x1", "x2"],
            group_var="subject_id",
            family="gaussian",
            cov_struct="exchangeable",
        )
        assert result.method == "gee_regression"
        assert "Intercept" in result.estimates
        assert "x1" in result.estimates
        assert "x2" in result.estimates
        assert result.model_metrics["n_groups"] == 50
        assert result.sample_size == 200
        assert result.model_metrics["cov_struct"] == "exchangeable"
        assert "qic" in result.model_metrics
        
        # Validation R (tolérance 1e-3, V2 §6.3 : optimiseurs différents)
        expected_intercept = 1.91841
        expected_x1 = 0.47628
        expected_x2 = 0.29858
        
        assert abs(result.estimates["Intercept"] - expected_intercept) < 1e-3
        assert abs(result.estimates["x1"] - expected_x1) < 1e-3
        assert abs(result.estimates["x2"] - expected_x2) < 1e-3

    def test_gee_gaussian_ar1(self, longitudinal_data):
        """Test de base et validation R : structure AR-1."""
        result = run_gee_regression(
            longitudinal_data, "y", ["x1", "x2"],
            group_var="subject_id",
            time_var="time",
            family="gaussian",
            cov_struct="ar-1",
        )
        assert result.method == "gee_regression"
        assert result.model_metrics["cov_struct"] == "ar-1"
        
        # Validation R (tolérance 2e-3, V2 §6.3 : convergence légèrement différente pour AR-1)
        expected_intercept = 1.9150
        expected_x1 = 0.4791
        expected_x2 = 0.2738
        
        assert abs(result.estimates["Intercept"] - expected_intercept) < 2e-3
        assert abs(result.estimates["x1"] - expected_x1) < 2e-3
        assert abs(result.estimates["x2"] - expected_x2) < 2e-3

    def test_gee_gaussian_independence(self, longitudinal_data):
        """Test de base et validation R : structure independence."""
        result = run_gee_regression(
            longitudinal_data, "y", ["x1", "x2"],
            group_var="subject_id",
            family="gaussian",
            cov_struct="independence",
        )
        assert result.method == "gee_regression"
        assert result.model_metrics["cov_struct"] == "independence"
        
        # Validation R (tolérance 1e-3, V2 §6.3)
        expected_intercept = 1.9191
        expected_x1 = 0.4870
        expected_x2 = 0.2958
        
        assert abs(result.estimates["Intercept"] - expected_intercept) < 1e-3
        assert abs(result.estimates["x1"] - expected_x1) < 1e-3
        assert abs(result.estimates["x2"] - expected_x2) < 1e-3