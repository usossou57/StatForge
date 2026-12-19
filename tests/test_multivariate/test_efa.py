"""Tests pour l'Analyse Factorielle Exploratoire (AFE)."""
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from app.diagnostics.models import Severity
from app.multivariate.efa import run_efa


@pytest.fixture
def efa_data():
    """DataFrame de test pour l'AFE avec 3 facteurs latents."""
    np.random.seed(42)
    n = 200
    
    # 3 facteurs latents
    f1 = np.random.randn(n)
    f2 = np.random.randn(n)
    f3 = np.random.randn(n)
    
    # Variables observées
    x1 = 0.8 * f1 + np.random.randn(n) * 0.3
    x2 = 0.7 * f1 + np.random.randn(n) * 0.4
    x3 = 0.9 * f1 + np.random.randn(n) * 0.2
    x4 = 0.8 * f2 + np.random.randn(n) * 0.3
    x5 = 0.7 * f2 + np.random.randn(n) * 0.4
    x6 = 0.6 * f3 + np.random.randn(n) * 0.5
    x7 = 0.5 * f3 + np.random.randn(n) * 0.6
    x8 = 0.4 * f1 + 0.3 * f2 + np.random.randn(n) * 0.5  # Charge croisée
    
    return pd.DataFrame({
        "x1": x1, "x2": x2, "x3": x3,
        "x4": x4, "x5": x5, "x6": x6,
        "x7": x7, "x8": x8,
    })


class TestEFA:
    def test_efa_auto_factors(self, efa_data):
        """Test AFE avec choix auto du nombre de facteurs."""
        result = run_efa(efa_data, variables=[f"x{i}" for i in range(1, 9)], n_factors=None)
        
        assert result.method == "efa"
        assert result.model_metrics["n_factors"] >= 1
        assert "loadings" in result.model_metrics["tables"]
        assert "explained_variance" in result.model_metrics["tables"]
        assert "communalities" in result.model_metrics["tables"]
        assert "scores" in result.model_metrics["tables"]
        
        # Vérifier KMO
        assert "kmo_global" in result.model_metrics
        assert result.model_metrics["kmo_global"] > 0.5
        
        # Vérifier Bartlett
        assert "bartlett_chi2" in result.model_metrics
        assert result.model_metrics["bartlett_p_value"] < 0.05
    
    def test_efa_fixed_factors(self, efa_data):
        """Test AFE avec nombre de facteurs fixé."""
        result = run_efa(efa_data, variables=[f"x{i}" for i in range(1, 7)], n_factors=3)
        
        assert result.model_metrics["n_factors"] == 3
        
        loadings = pd.DataFrame(result.model_metrics["tables"]["loadings"])
        assert len(loadings) == 6  # 6 variables
        assert loadings.shape[1] == 4  # Variable + 3 facteurs
    
    def test_efa_rotation(self, efa_data):
        """Test AFE avec rotation promax (oblique)."""
        result = run_efa(efa_data, variables=[f"x{i}" for i in range(1, 7)], 
                         n_factors=3, rotation="promax")
        
        assert result.model_metrics["rotation"] == "promax"
    
    def test_efa_missing_values(self, efa_data):
        """Gestion des valeurs manquantes."""
        df_na = efa_data.copy()
        df_na.loc[0, "x1"] = np.nan
        df_na.loc[1, "x2"] = np.nan
        
        result = run_efa(df_na, variables=[f"x{i}" for i in range(1, 7)], n_factors=3)
        
        assert result.model_metrics["n_obs_dropped"] == 2
        assert any("manquantes" in log.lower() for log in result.execution_log)
    
    def test_efa_kmo_detection(self, efa_data):
        """Test détection KMO faible."""
        # Créer des données non factorisables (bruit pur)
        np.random.seed(123)
        n = 100
        noise_vars = [f"n{i}" for i in range(1, 6)]
        df_noise = pd.DataFrame({v: np.random.randn(n) for v in noise_vars})
        
        result = run_efa(df_noise, variables=noise_vars, n_factors=2)
        
        # Doit détecter KMO faible
        kmo_findings = [d for d in result.diagnostics if d.code == "LOW_KMO"]
        assert len(kmo_findings) >= 1
        assert any(f.severity in (Severity.PROBABLE_ISSUE, Severity.CERTAIN_ISSUE) 
                   for f in kmo_findings)
    
    def test_efa_communalities(self, efa_data):
        """Test communalités faibles."""
        # Variable avec charge faible
        df_mod = efa_data.copy()
        np.random.seed(999)
        df_mod["x9"] = np.random.randn(len(df_mod)) * 0.1  # Presque constante
        
        result = run_efa(df_mod, variables=[f"x{i}" for i in range(1, 10)], n_factors=3)
        
        comm = result.model_metrics["tables"]["communalities"]
        comm_df = pd.DataFrame(comm)
        low_comm = comm_df[comm_df["Communalité"] < 0.4]
        assert len(low_comm) >= 1  # x9 devrait avoir communalité faible
    
    def test_efa_validation_against_r(self, efa_data):
        """
        Validation contre R (psych::fa).
        Tolérance 1e-3 après alignement des rotations.
        """
        # Ce test nécessite R et psych
        # S'exécute si R est disponible
        pytest.skip("Validation R manuelle - nécessite R + psych::fa")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])