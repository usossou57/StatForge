"""Tests pour Kaplan-Meier et Log-Rank (Phase 21 T21.1)."""
import numpy as np
import pandas as pd
import pytest

from app.errors import InvalidMethodInputError
from app.survival.km import (
    plot_survival_curves,
    run_kaplan_meier,
    run_logrank_test,
)


@pytest.fixture
def survival_data():
    """Données de survie simples avec 2 groupes."""
    np.random.seed(42)
    n = 100

    # Groupe A : survie plus longue
    t_a = np.random.exponential(scale=50, size=n//2)
    e_a = np.random.binomial(1, 0.7, size=n//2)

    # Groupe B : survie plus courte
    t_b = np.random.exponential(scale=30, size=n//2)
    e_b = np.random.binomial(1, 0.8, size=n//2)

    df = pd.DataFrame({
        "time": np.concatenate([t_a, t_b]),
        "event": np.concatenate([e_a, e_b]),
        "group": ["A"] * (n//2) + ["B"] * (n//2),
    })
    return df


class TestKaplanMeier:
    def test_km_global(self, survival_data):
        """Test KM global sans groupe."""
        result = run_kaplan_meier(survival_data, "time", "event")
        
        assert result.method == "kaplan_meier"
        assert result.model_metrics["n_obs_used"] == 100
        assert "survival_table" in result.model_metrics["tables"]
        assert "median_survival" in result.model_metrics
        
        # La médiane doit être positive
        med = result.model_metrics["median_survival"]
        assert med is not None
        assert med > 0

    def test_km_by_group(self, survival_data):
        """Test KM stratifié par groupe."""
        result = run_kaplan_meier(survival_data, "time", "event", group="group")
        
        assert result.model_metrics["n_groups"] == 2
        assert "survival_table" in result.model_metrics["tables"]
        
        # Vérifier que les médianes par groupe sont présentes
        median_by_group = result.model_metrics["median_survival_by_group"]
        assert "A" in median_by_group
        assert "B" in median_by_group

    def test_km_missing_values(self, survival_data):
        """Gestion des valeurs manquantes."""
        df_na = survival_data.copy()
        df_na.loc[0, "time"] = np.nan
        df_na.loc[1, "event"] = np.nan
        
        result = run_kaplan_meier(df_na, "time", "event")

        assert result.model_metrics["n_obs_dropped"] == 2

    def test_km_median_confidence_interval(self, survival_data):
        """L'IC de la médiane encadre la médiane estimée."""
        result = run_kaplan_meier(survival_data, "time", "event")
        median = result.model_metrics["median_survival"]
        lower, upper = result.model_metrics["median_survival_ci"]
        assert median is not None
        assert lower is not None and upper is not None
        assert 0 < lower <= median <= upper

        grouped = run_kaplan_meier(
            survival_data, "time", "event", group="group"
        )
        medians = grouped.model_metrics["median_survival_by_group"]
        intervals = grouped.model_metrics["median_survival_ci_by_group"]
        for group, median_g in medians.items():
            assert median_g is not None
            lower_g, upper_g = intervals[group]
            assert lower_g is not None and upper_g is not None
            assert lower_g <= median_g <= upper_g

    def test_km_invalid_inputs(self, survival_data):
        """Les entrées invalides lèvent InvalidMethodInputError."""
        bad_event = survival_data.copy()
        bad_event.loc[0, "event"] = 2
        with pytest.raises(InvalidMethodInputError, match="uniquement 0 et 1"):
            run_kaplan_meier(bad_event, "time", "event")

        bad_time = survival_data.copy()
        bad_time["time"] = bad_time["time"].astype(str)
        with pytest.raises(InvalidMethodInputError, match="numérique"):
            run_kaplan_meier(bad_time, "time", "event")

        with pytest.raises(InvalidMethodInputError, match="Variables manquantes"):
            run_kaplan_meier(survival_data, "absente", "event")

        with pytest.raises(InvalidMethodInputError, match="Observations"):
            run_kaplan_meier(survival_data.head(5), "time", "event")

    def test_plot_survival_curves(self, survival_data):
        """plot_survival_curves trace les courbes globales et stratifiées."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig = plot_survival_curves(survival_data, "time", "event")
        assert hasattr(fig, "savefig")
        assert len(fig.axes[0].get_lines()) >= 1
        plt.close(fig)

        fig_group = plot_survival_curves(
            survival_data, "time", "event", group="group"
        )
        assert len(fig_group.axes[0].get_lines()) >= 2
        plt.close(fig_group)

        fig_ax, ax = plt.subplots()
        returned = plot_survival_curves(
            survival_data, "time", "event", ax=ax
        )
        assert returned is fig_ax
        plt.close(fig_ax)

    def test_plot_survival_curves_too_many_groups(self):
        """Plus de 10 groupes : graphique refusé explicitement."""
        n_groups = 11
        per_group = 10
        df = pd.DataFrame(
            {
                "time": np.arange(1, n_groups * per_group + 1, dtype=float),
                "event": [1] * (n_groups * per_group),
                "group": [
                    f"G{i}" for i in range(n_groups) for _ in range(per_group)
                ],
            }
        )
        with pytest.raises(InvalidMethodInputError, match="Trop de groupes"):
            plot_survival_curves(df, "time", "event", group="group")


class TestLogRankTest:
    def test_logrank_two_groups(self, survival_data):
        """Test log-rank entre 2 groupes."""
        result = run_logrank_test(survival_data, "time", "event", "group")
        
        assert result.method == "logrank_test"
        assert "p_value" in result.model_metrics
        assert "test_statistic" in result.model_metrics
        
        # Vérifier structure
        assert "groups_compared" in result.model_metrics
        assert len(result.model_metrics["groups_compared"]) == 2

    def test_logrank_invalid_groups(self, survival_data):
        """Erreur si pas exactement 2 groupes."""
        df_3groups = survival_data.copy()
        df_3groups.loc[0, "group"] = "C"
        
        with pytest.raises(InvalidMethodInputError, match="exactement 2 groupes"):
            run_logrank_test(df_3groups, "time", "event", "group")

    def test_logrank_insufficient_sample(self, survival_data):
        """Moins de 10 observations : erreur explicite."""
        with pytest.raises(InvalidMethodInputError, match="Observations"):
            run_logrank_test(survival_data.head(6), "time", "event", "group")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])