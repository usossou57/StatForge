"""Tests pour la fiabilité Weibull (Phase 21 T21.5)."""
import numpy as np
import pandas as pd
import pytest

from app.errors import InvalidMethodInputError
from app.survival.reliability import run_weibull_reliability


@pytest.fixture
def reliability_data():
    """Données de fiabilité Weibull avec paramètres connus."""
    np.random.seed(42)
    n = 150
    
    # Vrais paramètres : rho=1.5, lambda=100
    rho_true = 1.5
    lambda_true = 100.0
    
    # Générer données Weibull
    u = np.random.uniform(0, 1, n)
    t = lambda_true * (-np.log(u))**(1/rho_true)
    
    # Censure à 200
    censor = 200
    event = (t < censor).astype(int)
    time = np.minimum(t, censor)
    
    return pd.DataFrame({"time": time, "event": event})


class TestReliability:
    def test_weibull_reliability(self, reliability_data):
        """Test ajustement Weibull."""
        result = run_weibull_reliability(reliability_data, "time", "event")
        
        assert result.method == "weibull_reliability"
        assert "rho" in result.estimates
        assert "lambda" in result.estimates
        assert "MTTF" in result.model_metrics
        assert "B10" in result.model_metrics
        assert "B50" in result.model_metrics
        assert "reliability_curve" in result.model_metrics["tables"]
        
        # Vérifier que les paramètres sont raisonnables
        rho = result.estimates["rho"]
        lambda_ = result.estimates["lambda"]
        
        # Doivent être proches des vrais paramètres (rho=1.5, lambda=100)
        # Tolérance large car échantillon limité
        assert 1.0 < rho < 2.0
        assert 50 < lambda_ < 150

    def test_mttf_b10(self, reliability_data):
        """Test calcul MTTF et B10."""
        result = run_weibull_reliability(reliability_data, "time", "event")
        
        MTTF = result.model_metrics["MTTF"]
        B10 = result.model_metrics["B10"]
        B50 = result.model_metrics["B50"]
        
        assert MTTF > 0
        assert 0 < B10 < B50
        
        # Pour Weibull, B50 = lambda * (ln 2)^(1/rho) ≈ médiane
        # B10 = lambda * (-ln 0.9)^(1/rho)
        assert B10 < B50

    def test_reliability_curve(self, reliability_data):
        """Test courbe de fiabilité."""
        result = run_weibull_reliability(reliability_data, "time", "event")
        
        curve = result.model_metrics["tables"]["reliability_curve"]
        assert len(curve) > 0
        
        # La fiabilité doit décroître
        rel_values = [row["reliability"] for row in curve]
        for i in range(1, len(rel_values)):
            assert rel_values[i] <= rel_values[i-1] + 1e-10  # Non-croissante

    def test_reliability_confidence_intervals(self, reliability_data):
        """Les IC de MTTF, B10 et des paramètres sont valides et cohérents."""
        result = run_weibull_reliability(
            reliability_data, "time", "event", confidence_level=0.95
        )
        mttf = result.model_metrics["MTTF"]
        b10 = result.model_metrics["B10"]
        mttf_lower, mttf_upper = result.model_metrics["MTTF_ci"]
        b10_lower, b10_upper = result.model_metrics["B10_ci"]
        assert 0 < mttf_lower < mttf < mttf_upper
        assert 0 < b10_lower < b10 < b10_upper

        for param in ["rho", "lambda"]:
            assert result.standard_errors[param] > 0
            lower, upper = result.confidence_intervals[param]
            estimate = result.estimates[param]
            assert lower < estimate < upper

        wider = run_weibull_reliability(
            reliability_data, "time", "event", confidence_level=0.90
        )
        assert (wider.model_metrics["MTTF_ci"][1] - wider.model_metrics["MTTF_ci"][0]) < (
            mttf_upper - mttf_lower
        )

    def test_reliability_invalid_inputs(self, reliability_data):
        """Entrées invalides et échantillon trop petit lèvent une erreur."""
        with pytest.raises(InvalidMethodInputError, match="Observations"):
            run_weibull_reliability(reliability_data.head(5), "time", "event")

        bad_event = reliability_data.copy()
        bad_event.loc[0, "event"] = 2
        with pytest.raises(InvalidMethodInputError, match="uniquement 0 et 1"):
            run_weibull_reliability(bad_event, "time", "event")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])