"""Tests pour le modèle de Cox (Phase 21 T21.2)."""
import numpy as np
import pandas as pd
import pytest

from app.errors import InvalidMethodInputError
from app.survival.cox import run_cox_ph


@pytest.fixture
def cox_data():
    """Données pour test Cox avec effet connu."""
    np.random.seed(42)
    n = 200

    # Variables prédictives
    x1 = np.random.randn(n)
    x2 = np.random.randn(n)
    x3 = np.random.binomial(1, 0.5, n)

    # Vraie hazard ratio : x1=1.5, x2=0.8, x3=2.0
    # Hazard de base exponentiel
    baseline_hazard = 0.02
    linear_pred = 0.4 * x1 - 0.2 * x2 + 0.7 * x3
    hazard = baseline_hazard * np.exp(linear_pred)

    # Générer temps de survie
    u = np.random.uniform(0, 1, n)
    t = -np.log(u) / hazard

    # Censure administrative à 100
    censor_time = 100
    event = (t < censor_time).astype(int)
    time = np.minimum(t, censor_time)

    df = pd.DataFrame({
        "time": time,
        "event": event,
        "x1": x1,
        "x2": x2,
        "x3": x3,
    })
    return df


class TestCoxPH:
    def test_cox_basic(self, cox_data):
        """Test Cox basique."""
        result = run_cox_ph(cox_data, "time", "event", ["x1", "x2", "x3"])
        
        assert result.method == "cox_ph"
        assert "hazard_ratios" in result.model_metrics["tables"]
        assert result.model_metrics["concordance"] > 0.5
        assert result.model_metrics["n_events"] > 0

    def test_cox_hazard_ratios(self, cox_data):
        """Vérifier hazard ratios attendus."""
        result = run_cox_ph(cox_data, "time", "event", ["x1", "x2", "x3"])
        
        hr_table = result.model_metrics["tables"]["hazard_ratios"]
        hr_df = pd.DataFrame(hr_table)
        
        # x1: HR ~ 1.5 (exp(0.4))
        x1_hr = hr_df[hr_df["variable"] == "x1"]["hr"].values[0]
        assert 1.3 < x1_hr < 1.7
        
        # x3: HR ~ 2.0 (exp(0.7))
        x3_hr = hr_df[hr_df["variable"] == "x3"]["hr"].values[0]
        assert 1.8 < x3_hr < 2.3

    def test_cox_with_strata(self, cox_data):
        """Cox avec stratification."""
        cox_data["strata_var"] = np.random.choice(["S1", "S2"], len(cox_data))
        
        result = run_cox_ph(cox_data, "time", "event", ["x1", "x2"], strata="strata_var")
        
        assert result.method == "cox_ph"
        assert result.model_metrics["n_events"] > 0

    def test_cox_penalized(self, cox_data):
        """Cox avec régularisation ridge."""
        result = run_cox_ph(cox_data, "time", "event", ["x1", "x2", "x3"], penalizer=0.1)
        
        assert result.model_metrics["penalizer"] == 0.1
        assert result.method == "cox_ph"

    def test_cox_ph_diagnostic(self, cox_data):
        """Le diagnostic PH ne se déclenche pas sur des données PH."""
        result = run_cox_ph(cox_data, "time", "event", ["x1", "x2", "x3"])
        ph_diagnostics = [
            d for d in result.diagnostics if d.code == "PROPORTIONAL_HAZARDS_VIOLATED"
        ]
        assert ph_diagnostics == []

        non_ph = _make_non_ph_data()
        result_non_ph = run_cox_ph(non_ph, "time", "event", ["x"])
        ph_diagnostics = [
            d
            for d in result_non_ph.diagnostics
            if d.code == "PROPORTIONAL_HAZARDS_VIOLATED"
        ]
        assert len(ph_diagnostics) >= 1
        assert ph_diagnostics[0].details["variable"] == "x"
        assert ph_diagnostics[0].details["p_value"] < 0.05

        from lifelines import CoxPHFitter
        from lifelines.statistics import proportional_hazard_test

        from app.diagnostics.checks_survival import check_proportional_hazards

        cph = CoxPHFitter()
        cph.fit(non_ph, duration_col="time", event_col="event", formula="x")
        direct = check_proportional_hazards(
            proportional_hazard_test(cph, non_ph, time_transform="rank")
        )
        assert direct and direct[0].code == "PROPORTIONAL_HAZARDS_VIOLATED"

    def test_cox_with_entry(self, cox_data):
        """La troncature à gauche (entry) est prise en compte."""
        df = cox_data.copy()
        rng = np.random.default_rng(4)
        df["entry"] = rng.uniform(0.0, df["time"].to_numpy() * 0.5)

        result = run_cox_ph(
            df, "time", "event", ["x1", "x2", "x3"], entry="entry"
        )
        assert result.variables["entry"] == {"role": "entry"}
        assert np.isfinite(result.model_metrics["log_likelihood"])
        assert any("troncature à gauche" in w for w in result.warnings)
        assert 'entry_col="entry"' in result.generated_code

        reference = run_cox_ph(cox_data, "time", "event", ["x1", "x2", "x3"])
        assert result.model_metrics["log_likelihood"] != reference.model_metrics["log_likelihood"]

    def test_cox_entry_and_input_errors(self, cox_data):
        """Colonne entry absente ou données invalides : erreur explicite."""
        with pytest.raises(InvalidMethodInputError, match="Variables manquantes"):
            run_cox_ph(cox_data, "time", "event", ["x1"], entry="absente")

        bad_event = cox_data.copy()
        bad_event.loc[0, "event"] = 3
        with pytest.raises(InvalidMethodInputError, match="uniquement 0 et 1"):
            run_cox_ph(bad_event, "time", "event", ["x1"])


def _make_non_ph_data():
    """Construit un jeu où l'effet de x varie dans le temps (non-PH)."""
    rng = np.random.default_rng(20261219)
    n = 300
    x = np.r_[np.zeros(n // 2), np.ones(n // 2)]
    times = np.empty(n)
    for i in range(n):
        if x[i] == 0.0:
            times[i] = rng.exponential(1.0 / 0.2)
        else:
            cumulative_hazard = rng.exponential(1.0)
            if cumulative_hazard <= 1.0:
                times[i] = cumulative_hazard
            else:
                times[i] = 1.0 + (cumulative_hazard - 1.0) / 0.02
    censor = 20.0
    time = np.minimum(times, censor)
    event = (times <= censor).astype(int)
    return pd.DataFrame({"time": time, "event": event, "x": x})


if __name__ == "__main__":
    pytest.main([__file__, "-v"])