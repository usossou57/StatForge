"""Tests pour les risques concurrents (Phase 21 T21.4)."""
import numpy as np
import pandas as pd
import pytest

from app.errors import InvalidMethodInputError
from app.survival.competing import run_cumulative_incidence


@pytest.fixture
def competing_data():
    """Données pour risques concurrents : 2 types d'événements + censure."""
    np.random.seed(42)
    n = 200

    # Facteur latent
    f = np.random.randn(n)

    # Risque 1 : événement d'intérêt
    h1 = 0.02 * np.exp(0.5 * f)
    t1 = np.random.exponential(1/h1)

    # Risque 2 : risque compétiteur
    h2 = 0.03 * np.exp(-0.3 * f)
    t2 = np.random.exponential(1/h2)

    # Temps observé = min(t1, t2, censure)
    censor = np.random.exponential(100, n)
    t_obs = np.minimum(np.minimum(t1, t2), censor)

    # Type d'événement : 0=censuré, 1=événement d'intérêt, 2=risque concurrent
    event_type = np.zeros(n, dtype=int)
    event_type[(t1 <= t2) & (t1 <= censor)] = 1
    event_type[(t2 < t1) & (t2 <= censor)] = 2

    return pd.DataFrame({
        "time": t_obs,
        "event_type": event_type,
        "covariate": np.random.randn(n),
    })


class TestCompetingRisks:
    def test_cumulative_incidence_basic(self, competing_data):
        """Test incidence cumulative basique."""
        result = run_cumulative_incidence(
            competing_data, "time", "event_type", event_of_interest=1
        )

        assert result.method == "competing_risks"
        assert "cumulative_incidence" in result.model_metrics["tables"]
        assert result.model_metrics["event_of_interest"] == 1

    def test_cumulative_incidence_with_group(self, competing_data):
        """Incidence cumulative stratifiée."""
        competing_data["group"] = np.random.choice(["A", "B"], len(competing_data))

        result = run_cumulative_incidence(
            competing_data, "time", "event_type", event_of_interest=1, group="group"
        )

        assert result.model_metrics["n_groups"] == 2
        assert "cumulative_incidence" in result.model_metrics["tables"]

        # Vérifier que les groupes sont dans la table
        ci_table = pd.DataFrame(result.model_metrics["tables"]["cumulative_incidence"])
        assert "group" in ci_table.columns

    def test_invalid_event_of_interest(self, competing_data):
        """Erreur si event_of_interest absent."""
        with pytest.raises(InvalidMethodInputError, match="absent"):
            run_cumulative_incidence(competing_data, "time", "event_type", event_of_interest=99)

    def test_cumulative_incidence_bounds_and_monotonicity(self, competing_data):
        """L'incidence cumulée est croissante et bornée dans [0, 1]."""
        result = run_cumulative_incidence(
            competing_data, "time", "event_type", event_of_interest=1
        )
        table = pd.DataFrame(
            result.model_metrics["tables"]["cumulative_incidence"]
        ).sort_values("time")
        times = table["time"].to_numpy(dtype=float)
        incidence = table["cumulative_incidence"].to_numpy(dtype=float)
        assert table["cumulative_incidence"].iloc[0] == pytest.approx(0.0)
        assert np.all(np.diff(times) >= -1e-12)
        assert np.all(np.diff(incidence) >= -1e-12)
        assert np.all((incidence >= 0.0) & (incidence <= 1.0))

    def test_cumulative_incidence_errors(self, competing_data):
        """Échantillon insuffisant et entrées invalides lèvent une erreur."""
        small = pd.DataFrame(
            {
                "time": [1.0, 2.0, 3.0, 4.0, 5.0],
                "event_type": [0, 1, 2, 0, 1],
            }
        )
        with pytest.raises(InvalidMethodInputError, match="Observations"):
            run_cumulative_incidence(small, "time", "event_type", event_of_interest=1)

        with pytest.raises(InvalidMethodInputError, match="Variables manquantes"):
            run_cumulative_incidence(
                competing_data, "temps_absent", "event_type", event_of_interest=1
            )

        bad_time = competing_data.copy()
        bad_time["time"] = bad_time["time"].astype(str)
        with pytest.raises(InvalidMethodInputError, match="numérique"):
            run_cumulative_incidence(bad_time, "time", "event_type", event_of_interest=1)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])