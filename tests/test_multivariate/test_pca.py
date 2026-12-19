"""Tests pour l'Analyse en Composantes Principales (ACP)."""
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from app.multivariate.pca import run_pca


@pytest.fixture
def sample_df():
    """DataFrame de test pour l'ACP avec des corrélations connues."""
    np.random.seed(42)
    n = 100
    # Variable latente commune
    z = np.random.randn(n)
    # Variables observées corrélées à z
    x1 = z + np.random.randn(n) * 0.5
    x2 = z + np.random.randn(n) * 0.5
    x3 = np.random.randn(n) * 0.5  # Moins corrélée, bruit
    return pd.DataFrame({"var1": x1, "var2": x2, "var3": x3})


def test_pca_nominal(sample_df):
    """Cas nominal : ACP avec standardisation et n_components automatique."""
    result = run_pca(sample_df, variables=["var1", "var2", "var3"], n_components=None, standardize=True)
    
    assert result.method == "pca"
    assert "explained_variance" in result.model_metrics["tables"]
    assert "loadings" in result.model_metrics["tables"]
    assert "scores" in result.model_metrics["tables"]
    
    ev_table = result.model_metrics["tables"]["explained_variance"]
    # Doit retenir au moins 2 composantes, et la variance cumulée doit être cohérente
    assert len(ev_table) >= 2
    assert ev_table[-1]["Variance cumulée (%)"] >= 80.0 or len(ev_table) == 3


def test_pca_fixed_components(sample_df):
    """Cas avec nombre de composantes fixé explicitement."""
    result = run_pca(sample_df, variables=["var1", "var2", "var3"], n_components=2, standardize=True)
    
    loadings = result.model_metrics["tables"]["loadings"]
    # 3 variables, 2 composantes (après reset_index, il y a la colonne 'index')
    assert len(loadings) == 3
    assert result.model_metrics["n_components"] == 2


def test_pca_missing_values(sample_df):
    """Gestion des valeurs manquantes (dropna)."""
    df_na = sample_df.copy()
    df_na.loc[0, "var1"] = np.nan
    df_na.loc[1, "var2"] = np.nan
    
    result = run_pca(df_na, variables=["var1", "var2", "var3"], n_components=2, standardize=True)
    
    assert result.model_metrics["n_obs_dropped"] == 2
    assert any("manquantes" in log.lower() for log in result.execution_log)


def test_pca_validation_against_r(sample_df):
    """
    Validation contre R (prcomp).
    Tolérance rel=1e-6 au signe près des axes (les composantes principales 
    peuvent être inversées d'un signe à l'autre selon l'implémentation SVD).
    """
    # 1. Exécution Python
    result = run_pca(sample_df, variables=["var1", "var2", "var3"], n_components=3, standardize=True)
    py_loadings = pd.DataFrame(result.model_metrics["tables"]["loadings"]).set_index("index").values
    py_var = [row["Variance expliquée (%)"] / 100.0 for row in result.model_metrics["tables"]["explained_variance"]]
    py_var = np.array(py_var)
    
    # 2. Préparation du script R de référence
    r_script = """
    library(jsonlite)
    df <- read.csv("data.csv")
    pca_res <- prcomp(df[, c("var1", "var2", "var3")], scale. = TRUE)
    
    # Normalisation du signe : on force le premier élément non nul de chaque composante à être positif
    # pour assurer la comparabilité avec Python
    loadings <- pca_res$rotation
    for (i in 1:ncol(loadings)) {
        idx <- which(abs(loadings[, i]) > 1e-8)[1]
        if (!is.na(idx) && loadings[idx, i] < 0) {
            loadings[, i] <- -loadings[, i]
        }
    }
    
    out <- list(
        variance = pca_res$sdev^2 / sum(pca_res$sdev^2),
        loadings = loadings
    )
    write_json(out, "r_result.json", auto_unbox = TRUE, digits = 10)
    """
    
    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = Path(tmpdir) / "data.csv"
        json_path = Path(tmpdir) / "r_result.json"
        script_path = Path(tmpdir) / "test_pca.R"
        
        sample_df.to_csv(csv_path, index=False)
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(r_script)
        
        # Exécution de R
        proc = subprocess.run(
            ["Rscript", str(script_path)],
            cwd=tmpdir,
            capture_output=True,
            text=True,
            check=False,
        )
        
        if proc.returncode != 0:
            pytest.skip(f"R n'est pas installé ou prcomp a échoué : {proc.stderr}")
        
        with open(json_path, "r", encoding="utf-8") as f:
            r_result = json.load(f)
        
        r_var = np.array(r_result["variance"])
        r_loadings = np.array(r_result["loadings"])
        
        # 3. Comparaison avec tolérance
        assert_allclose(py_var, r_var, rtol=1e-6, err_msg="Variance expliquée différente de R")
        
        # Pour les loadings, on vérifie que py_loadings est proche de r_loadings OU -r_loadings
        for i in range(py_loadings.shape[1]):
            py_col = py_loadings[:, i]
            r_col = r_loadings[:, i]
            
            diff_same = np.abs(py_col - r_col).max()
            diff_opposite = np.abs(py_col + r_col).max()
            
            assert min(diff_same, diff_opposite) < 1e-6, f"Loadings de la composante {i+1} différents de R (au signe près)"