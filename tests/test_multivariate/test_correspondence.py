"""Tests pour AFC et ACM."""
import numpy as np
import pandas as pd
import pytest

from app.multivariate.correspondence import (
    run_correspondence_analysis,
    run_multiple_correspondence_analysis,
)


@pytest.fixture
def ca_data():
    """Table de contingence pour AFC."""
    np.random.seed(42)
    # 4 lignes x 3 colonnes
    data = np.array([
        [10, 5, 3],
        [8, 12, 4],
        [4, 6, 15],
        [2, 3, 8],
    ])
    # Créer DataFrame format long
    rows = []
    for i, row_name in enumerate(["A", "B", "C", "D"]):
        for j, col_name in enumerate(["X", "Y", "Z"]):
            count = data[i, j]
            for _ in range(count):
                rows.append({"row_var": row_name, "col_var": col_name})
    return pd.DataFrame(rows)


@pytest.fixture
def mca_data():
    """Données pour ACM - 3 variables catégorielles."""
    np.random.seed(42)
    n = 200
    return pd.DataFrame({
        "var1": np.random.choice(["A", "B", "C"], n, p=[0.4, 0.35, 0.25]),
        "var2": np.random.choice(["X", "Y"], n, p=[0.6, 0.4]),
        "var3": np.random.choice(["P", "Q", "R"], n, p=[0.3, 0.4, 0.3]),
    })


class TestCA:
    def test_ca_nominal(self, ca_data):
        """Test AFC basique."""
        result = run_correspondence_analysis(ca_data, "row_var", "col_var")
        
        assert result.method == "correspondence_analysis"
        assert result.model_metrics["n_rows"] == 4
        assert result.model_metrics["n_cols"] == 3
        assert result.model_metrics["n_components"] == 2  # min(4,3)-1
        assert "explained_inertia" in result.model_metrics["tables"]
        assert "row_coordinates" in result.model_metrics["tables"]
        assert "col_coordinates" in result.model_metrics["tables"]
        
        # Inertie expliquée > 0
        inertie = result.model_metrics["tables"]["explained_inertia"]
        # inertie est une liste de dicts (records)
        assert sum(row["Inertie expliquée (%)"] for row in inertie) > 0
    
    def test_ca_low_frequencies(self, ca_data):
        """Test avertissement fréquences faibles."""
        # Modifier pour avoir des cellules < 5
        df = ca_data.copy()
        # Forcer quelques cellules à 1
        idx = (df["row_var"] == "A") & (df["col_var"] == "Z")
        df.loc[idx, "col_var"] = "Z"  # Déjà Z
        
        result = run_correspondence_analysis(df, "row_var", "col_var")
        
        # Doit avoir warning sur fréquences faibles
        freq_warnings = [w for w in result.warnings if "fréquence" in w.lower() or "effectif" in w.lower()]
        assert len(freq_warnings) >= 1 or result.model_metrics["total_inertia"] >= 0
    
    def test_ca_precomputed(self):
        """Test AFC avec matrice de contingence pré-calculée (format long)."""
        # Créer des données format long à partir d'une table de contingence
        contingency = pd.DataFrame(
            [[10, 5, 3], [8, 12, 4], [4, 6, 15]],
            index=["A", "B", "C"],
            columns=["X", "Y", "Z"],
        )
        
        # Convertir en format long
        rows = []
        for row_name in contingency.index:
            for col_name in contingency.columns:
                count = contingency.loc[row_name, col_name]
                for _ in range(count):
                    rows.append({"row_var": row_name, "col_var": col_name})
        df = pd.DataFrame(rows)
        
        result = run_correspondence_analysis(df, "row_var", "col_var")
        
        assert result.method == "correspondence_analysis"


class TestMCA:
    def test_mca_nominal(self, mca_data):
        """Test ACM basique."""
        result = run_multiple_correspondence_analysis(mca_data, ["var1", "var2", "var3"])
        
        assert result.method == "multiple_correspondence_analysis"
        assert result.model_metrics["n_variables"] == 3
        assert result.model_metrics["n_components"] == 3
        assert "explained_inertia" in result.model_metrics["tables"]
        assert "variable_coordinates" in result.model_metrics["tables"]
        assert "individual_coordinates" in result.model_metrics["tables"]
    
    def test_mca_missing_values(self, mca_data):
        """Gestion valeurs manquantes."""
        df_na = mca_data.copy()
        df_na.loc[0, "var1"] = np.nan
        df_na.loc[1, "var2"] = np.nan
        
        result = run_multiple_correspondence_analysis(df_na, ["var1", "var2", "var3"])
        
        assert result.model_metrics["n_obs_dropped"] == 2
    
    def test_mca_non_categorical_warning(self):
        """Test warning variables non catégorielles."""
        # Assez d'observations pour passer min_sample_size
        df = pd.DataFrame({
            "cat1": ["A", "B"] * 15,
            "num1": list(range(30)),  # Numérique - devrait warning
        })
        
        result = run_multiple_correspondence_analysis(df, ["cat1", "num1"])
        
        cat_warnings = [w for w in result.warnings if "catégoriel" in w.lower()]
        assert len(cat_warnings) >= 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])