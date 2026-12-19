"""Tests pour les modèles AFT (Phase 21 T21.3)."""
import numpy as np
import pandas as pd
import pytest

from app.survival.aft import run_aft


@pytest.fixture
def aft_data():
    """Données pour AFT avec effet connu."""
    np.random.seed(42)
    n = 200

    x1 = np.random.randn(n)
    x2 = np.random.randn(n)

    # AFT Weibull : log(T) = beta0 + beta1*x1 + beta2*x2 + epsilon
    # epsilon ~ Extrême valeur (Weibull)
    beta0 = 3.0
    beta1 = -0.3  # facteur d'accélération exp(-0.3) = 0.74
    beta2 = 0.2   # facteur exp(0.2) = 1.22

    linear_pred = beta0 + beta1 * x1 + beta2 * x2
    # Weibull : T = exp(linear_pred) * epsilon, epsilon ~ Weibull
    scale = np.exp(linear_pred)
    shape = 1.5
    t = np.random.weibull(shape, n) * scale

    # Censure
    censor_time = 50
    event = (t < censor_time).astype(int)
    time = np.minimum(t, censor_time)

    return pd.DataFrame({
        "time": time,
        "event": event,
        "x1": x1,
        "x2": x2,
    })


class TestAFT:
    def test_aft_weibull(self, aft_data):
        """Test AFT Weibull."""
        result = run_aft(aft_data, "time", "event", ["x1", "x2"], distribution="weibull")
        
        assert result.method == "aft_regression"
        assert result.model_metrics["distribution"] == "weibull"
        assert "acceleration_factors" in result.model_metrics["tables"]
        
        # x1 : AF ~ exp(-0.3) = 0.74
        af_table = pd.DataFrame(result.model_metrics["tables"]["acceleration_factors"])
        x1_af = af_table[af_table["variable"] == "x1"]["af"].values[0]
        assert 0.65 < x1_af < 0.85
        
        # x2 : AF ~ exp(0.2) = 1.22
        x2_af = af_table[af_table["variable"] == "x2"]["af"].values[0]
        assert 1.1 < x2_af < 1.35

    def test_aft_lognormal(self, aft_data):
        """Test AFT Log-Normal."""
        result = run_aft(aft_data, "time", "event", ["x1", "x2"], distribution="lognormal")
        
        assert result.model_metrics["distribution"] == "lognormal"
        assert "acceleration_factors" in result.model_metrics["tables"]

    def test_aft_loglogistic(self, aft_data):
        """Test AFT Log-Logistic."""
        result = run_aft(aft_data, "time", "event", ["x1", "x2"], distribution="loglogistic")
        
        assert result.model_metrics["distribution"] == "loglogistic"

    def test_aft_aic_comparison(self, aft_data):
        """Comparaison AIC entre distributions."""
        weibull_result = run_aft(aft_data, "time", "event", ["x1", "x2"], distribution="weibull")
        lognormal_result = run_aft(aft_data, "time", "event", ["x1", "x2"], distribution="lognormal")
        loglogistic_result = run_aft(aft_data, "time", "event", ["x1", "x2"], distribution="loglogistic")
        
        aic_w = weibull_result.model_metrics["aic"]
        aic_ln = lognormal_result.model_metrics["aic"]
        aic_ll = loglogistic_result.model_metrics["aic"]
        
        # Tous les AIC doivent être finis
        assert np.isfinite(aic_w)
        assert np.isfinite(aic_ln)
        assert np.isfinite(aic_ll)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])