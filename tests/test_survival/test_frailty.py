"""Tests pour le modèle de Cox avec Frailty via R (Phase 21 T21.6)."""
import numpy as np
import pandas as pd
import pytest

from app.errors import InvalidMethodInputError
from app.survival.frailty import run_cox_frailty


@pytest.fixture
def frailty_data():
    """Données groupées pour test frailty."""
    np.random.seed(42)
    n_groups = 20
    obs_per_group = 15
    n = n_groups * obs_per_group

    # Groupes
    group = np.repeat(np.arange(n_groups), obs_per_group)
    
    # Effet aléatoire par groupe (frailty)
    u_group = np.repeat(np.random.randn(n_groups) * 0.5, obs_per_group)
    
    # Prédicteurs
    x1 = np.random.randn(n)
    x2 = np.random.randn(n)
    
    # Hazard de base + effet fixe + frailty
    baseline = 0.02
    linear = 0.4 * x1 + 0.3 * x2 + u_group
    hazard = baseline * np.exp(linear)
    
    u = np.random.uniform(0, 1, n)
    t = -np.log(u) / hazard
    
    # Censure
    censor = 100
    event = (t < censor).astype(int)
    time = np.minimum(t, censor)
    
    return pd.DataFrame({
        "time": time,
        "event": event,
        "x1": x1,
        "x2": x2,
        "group": group,
    })


class TestFrailty:
    @pytest.mark.r_required
    def test_frailty_basic(self, frailty_data):
        """Test modèle frailty basique."""
        result = run_cox_frailty(
            frailty_data, "time", "event", ["x1", "x2"], "group"
        )
        
        assert result.method == "cox_frailty"
        assert result.model_metrics["method_family"] == "survival"
        assert result.model_metrics["n_obs"] == 300
        assert result.model_metrics["n_events"] > 0
        assert result.model_metrics["n_groups"] == 20
        assert np.isfinite(result.model_metrics["log_likelihood"])
        assert np.isfinite(result.model_metrics["aic"])
        assert np.isfinite(result.model_metrics["bic"])

        assert set(result.estimates) == {"x1", "x2"}
        assert set(result.standard_errors) == {"x1", "x2"}
        assert set(result.p_values) == {"x1", "x2"}
        for term in ["x1", "x2"]:
            assert np.isfinite(result.estimates[term])
            assert result.standard_errors[term] > 0
            assert 0 <= result.p_values[term] <= 1
            lower, upper = result.confidence_intervals[term]
            assert lower < result.estimates[term] < upper
        assert 0.2 < result.estimates["x1"] < 0.7
        assert 0.05 < result.estimates["x2"] < 0.55

        var_frailty = result.model_metrics["variance_frailty"]
        assert np.isfinite(var_frailty)
        assert var_frailty >= 0
        assert result.warnings == []

        assert "frailty(" in result.generated_code
        assert "Rscript" in result.generated_code
        compile(result.generated_code, "<frailty_codegen>", "exec")

    @pytest.mark.r_required
    def test_frailty_vs_cox(self, frailty_data):
        """Comparaison frailty vs Cox simple."""
        from app.survival.cox import run_cox_ph
        
        # Cox simple
        cox_result = run_cox_ph(frailty_data, "time", "event", ["x1", "x2"])
        
        # Frailty
        frailty_result = run_cox_frailty(
            frailty_data, "time", "event", ["x1", "x2"], "group"
        )
        
        # Les deux doivent converger
        assert cox_result.method == "cox_ph"
        assert frailty_result.method == "cox_frailty"
        
        # Le frailty doit capturer une variance
        var_frailty = frailty_result.model_metrics.get("variance_frailty")
        if not np.isnan(var_frailty):
            assert var_frailty >= 0

    @pytest.mark.r_required
    def test_frailty_invalid_inputs(self, frailty_data):
        """Un seul cluster ou un échantillon trop petit lève une erreur."""
        single_cluster = frailty_data.copy()
        single_cluster["group"] = 1
        with pytest.raises(InvalidMethodInputError, match="au moins 2 groupes"):
            run_cox_frailty(
                single_cluster, "time", "event", ["x1", "x2"], "group"
            )

        with pytest.raises(InvalidMethodInputError, match="Observations"):
            run_cox_frailty(
                frailty_data.head(20), "time", "event", ["x1", "x2"], "group"
            )

        with pytest.raises(InvalidMethodInputError, match="Variables manquantes"):
            run_cox_frailty(
                frailty_data, "time", "event", ["x1", "absent"], "group"
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])