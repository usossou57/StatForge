"""Tests pour les modèles à effets mixtes (LMM, GLMM).
Inclut validation contre R (V2 §6.3, T12).
"""
import numpy as np
import pandas as pd
import pytest

# ← CORRECTION : importer depuis les deux fichiers respectifs
from app.statistics.regression_mixed import run_mixed_effects_regression
from app.statistics.mixed import run_glmm

# ============================================================================
# Données de test (graine fixe pour reproductibilité)
# ============================================================================


@pytest.fixture
def mixed_data():
    """Données groupées pour test LMM.
    
    Structure : 20 groupes de 10 observations chacun (n=200).
    Modèle : y = 2 + 0.5*x1 + 0.3*x2 + u_group + epsilon
    où u_group ~ N(0, 1) et epsilon ~ N(0, 0.5)
    """
    np.random.seed(42)
    n_groups = 20
    obs_per_group = 10
    n = n_groups * obs_per_group
    
    # Variables de groupe
    group = np.repeat(np.arange(n_groups), obs_per_group)
    
    # Prédicteurs fixes
    x1 = np.random.randn(n)
    x2 = np.random.randn(n)
    
    # Effets aléatoires (intercept par groupe)
    u_group = np.repeat(np.random.randn(n_groups) * 1.0, obs_per_group)
    
    # Résidus
    epsilon = np.random.randn(n) * 0.5
    
    # Variable cible
    y = 2.0 + 0.5 * x1 + 0.3 * x2 + u_group + epsilon
    
    df = pd.DataFrame({
        "y": y,
        "x1": x1,
        "x2": x2,
        "group": group,
    })
    
    # Sauvegarder pour validation R
    df.to_csv("validation/data_mixed_python.csv", index=False)
    
    return df


# ============================================================================
# Tests LMM
# ============================================================================

class TestMixedEffectsRegression:
    def test_fit_mixed(self, mixed_data):
        """Test de base du modèle à effets mixtes."""
        # ← CORRECTION : utiliser 'group_var' au lieu de 'group'
        result = run_mixed_effects_regression(
            mixed_data, "y", ["x1", "x2"], group_var="group"
        )
        assert result.method == "mixed_effects_regression"
        assert "Intercept" in result.estimates
        assert "x1" in result.estimates
        assert "x2" in result.estimates
        assert result.model_metrics["n_groups"] == 20
        assert result.sample_size == 200
        assert "icc" in result.model_metrics
        assert 0 <= result.model_metrics["icc"] <= 1
        assert "aic" in result.model_metrics

    def test_mixed_vs_r(self, mixed_data):
        """Validation contre R : lme4::lmer(y ~ x1 + x2 + (1|group))
        
        Tolérance rel=1e-3 pour les coefficients et 1e-1 pour les métriques globales,
        justifiée par les différences d'optimiseurs REML entre statsmodels et lme4 (V2 §6.3).
        """
        # ← CORRECTION : utiliser 'group_var' au lieu de 'group'
        result = run_mixed_effects_regression(
            mixed_data, "y", ["x1", "x2"], group_var="group"
        )
        
        # Valeurs exactes extraites de R (r_validation_mixed.R)
        expected_intercept = 1.9414127
        expected_x1 = 0.5020822
        expected_x2 = 0.2607041
        expected_icc = 0.7561915
        expected_loglik = -188.6169
        expected_aic = 387.2339
        expected_bic = 403.7255
        
        # Vérification des effets fixes
        assert abs(result.estimates["Intercept"] - expected_intercept) < 1e-3
        assert abs(result.estimates["x1"] - expected_x1) < 1e-3
        assert abs(result.estimates["x2"] - expected_x2) < 1e-3
        
        # Vérification des métriques
        assert abs(result.model_metrics["icc"] - expected_icc) < 1e-3
        assert abs(result.model_metrics["log_likelihood"] - expected_loglik) < 1e-1
        assert abs(result.model_metrics["aic"] - expected_aic) < 1e-1
        assert abs(result.model_metrics["bic"] - expected_bic) < 1e-1
        
        assert result.model_metrics["n_obs"] == 200
        assert result.model_metrics["n_groups"] == 20



# ============================================================================
# Tests GLMM (via R)
# ============================================================================

@pytest.mark.r_required
class TestGLMMRegression:
    def test_fit_glmm_binomial(self, mixed_data):
        """Test de base du GLMM binomial via R."""
        # On transforme 'y' en binaire pour ce test (ex: y > médiane)
        df_bin = mixed_data.copy()
        df_bin["y_bin"] = (df_bin["y"] > df_bin["y"].median()).astype(int)
        
        result = run_glmm(
            df_bin, "y_bin", ["x1", "x2"], group="group", family="binomial"
        )
        assert result.method == "glmm_regression"
        assert "(Intercept)" in result.estimates
        assert "x1" in result.estimates
        assert result.model_metrics["n_groups"] == 20
        assert result.sample_size == 200
        assert "variance_group" in result.model_metrics

    def test_glmm_vs_r(self, mixed_data):
        """Validation contre R : lme4::glmer(y_bin ~ x1 + x2 + (1|group), family=binomial)
        
        Tolérance 1e-3 pour les coefficients et 1e-2 pour les métriques globales,
        justifiée par les différences de précision flottante entre le pont JSON et R direct (V2 §6.3).
        """
        df_bin = mixed_data.copy()
        df_bin["y_bin"] = (df_bin["y"] > df_bin["y"].median()).astype(int)
        df_bin.to_csv("validation/data_glmm_python.csv", index=False)
        
        result = run_glmm(
            df_bin, "y_bin", ["x1", "x2"], group="group", family="binomial"
        )
        
        # Valeurs exactes extraites de R (r_validation_glmm.R)
        expected_intercept = -0.2687141
        expected_x1 = 2.59624
        expected_x2 = 1.443065
        expected_loglik = -66.73938
        expected_aic = 141.4788
        expected_bic = 154.672
        expected_variance_group = 21.81829
        
        # Vérification des coefficients (tolérance 1e-3)
        assert abs(result.estimates["(Intercept)"] - expected_intercept) < 1e-3
        assert abs(result.estimates["x1"] - expected_x1) < 1e-3
        assert abs(result.estimates["x2"] - expected_x2) < 1e-3
        
        # Vérification des métriques (tolérance 1e-2)
        assert abs(result.model_metrics["log_likelihood"] - expected_loglik) < 1e-2
        assert abs(result.model_metrics["aic"] - expected_aic) < 1e-2
        assert abs(result.model_metrics["bic"] - expected_bic) < 1e-2
        assert abs(result.model_metrics["variance_group"] - expected_variance_group) < 1e-2
        
        assert result.model_metrics["n_obs"] == 200
        assert result.model_metrics["n_groups"] == 20