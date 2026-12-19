"""Tests pour les diagnostics de régression."""
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from app.diagnostics.checks_regression import (
    run_regression_diagnostics,
    check_heteroscedasticity,
    check_residual_normality,
    check_autocorrelation,
    check_overdispersion,
    check_convergence,
    run_all_regression_diagnostics,
)
from app.diagnostics.models import Severity


@pytest.fixture
def regression_data():
    """Données de régression pour tests de diagnostics."""
    np.random.seed(42)
    n = 100
    x1 = np.random.randn(n)
    x2 = np.random.randn(n)
    
    # Relation linéaire + bruit
    y = 2.0 * x1 + 1.5 * x2 + np.random.randn(n) * 0.5
    
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2})
    return df


class TestRegressionDiagnostics:
    def test_basic_diagnostics(self, regression_data):
        """Test de base des diagnostics."""
        result = run_regression_diagnostics(
            regression_data, "y", ["x1", "x2"], model_type="ols"
        )
        
        assert result.method == "ols_regression_diagnostics"
        assert len(result.residuals) == 100
        assert len(result.fitted_values) == 100
        assert "shapiro_wilk" in result.normality_tests
        assert "breusch_pagan" in result.homoscedasticity_tests
        assert "durbin_watson" in result.autocorrelation_tests
        assert len(result.vif) == 2  # x1 et x2
        assert len(result.cooks_distance) == 100
        assert len(result.leverage) == 100

    def test_normality_tests(self, regression_data):
        """Test des tests de normalité."""
        result = run_regression_diagnostics(
            regression_data, "y", ["x1", "x2"], model_type="ols"
        )
        
        # Shapiro-Wilk
        assert "statistic" in result.normality_tests["shapiro_wilk"]
        assert "p_value" in result.normality_tests["shapiro_wilk"]
        assert "normal" in result.normality_tests["shapiro_wilk"]
        
        # Jarque-Bera
        assert "statistic" in result.normality_tests["jarque_bera"]
        assert "p_value" in result.normality_tests["jarque_bera"]

    def test_homoscedasticity_tests(self, regression_data):
        """Test des tests d'homoscédasticité."""
        result = run_regression_diagnostics(
            regression_data, "y", ["x1", "x2"], model_type="ols"
        )
        
        # Breusch-Pagan
        assert "statistic" in result.homoscedasticity_tests["breusch_pagan"]
        assert "p_value" in result.homoscedasticity_tests["breusch_pagan"]
        assert "homoscedastic" in result.homoscedasticity_tests["breusch_pagan"]

    def test_vif_calculation(self, regression_data):
        """Test du calcul du VIF."""
        result = run_regression_diagnostics(
            regression_data, "y", ["x1", "x2"], model_type="ols"
        )
        
        assert "x1" in result.vif
        assert "x2" in result.vif
        assert result.vif["x1"] > 0
        assert result.vif["x2"] > 0

    def test_plots_generation(self, regression_data, tmp_path):
        """Test de la génération des graphiques."""
        output_dir = str(tmp_path / "diagnostics")
        result = run_regression_diagnostics(
            regression_data, "y", ["x1", "x2"], 
            model_type="ols", 
            output_dir=output_dir
        )
        
        assert "residuals_vs_fitted" in result.plots
        assert "qq_plot" in result.plots
        assert "scale_location" in result.plots
        assert "residuals_vs_leverage" in result.plots
        
        # Vérifier que les fichiers existent
        import os
        for plot_path in result.plots.values():
            assert os.path.exists(plot_path)

    def test_generated_code(self, regression_data):
        """Test que le code reproductible est généré."""
        result = run_regression_diagnostics(
            regression_data, "y", ["x1", "x2"], model_type="ols"
        )
        
        assert len(result.generated_code) > 0
        assert "import pandas as pd" in result.generated_code
        assert "import statsmodels.api as sm" in result.generated_code

    def test_assumptions_interpretation(self, regression_data):
        """Test de l'interprétation des hypothèses."""
        result = run_regression_diagnostics(
            regression_data, "y", ["x1", "x2"], model_type="ols"
        )
        
        # Vérifier que les hypothèses sont évaluées
        assert "normality" in result.assumptions_met
        assert "homoscedasticity" in result.assumptions_met
        assert "no_autocorrelation" in result.assumptions_met
        assert "no_multicollinearity" in result.assumptions_met
        assert "no_influential_points" in result.assumptions_met


# ============================================================================
# Tests pour les 5 fonctions DiagnosticFinding individuelles (T18.5)
# ============================================================================


@pytest.fixture
def ols_result_clean(regression_data):
    """Résultat OLS sur données propres (linéaires, homoscédastiques, normales)."""
    formula = "y ~ x1 + x2"
    model = sm.OLS.from_formula(formula, data=regression_data)
    return model.fit()


@pytest.fixture
def ols_result_heteroscedastic():
    """Résultat OLS avec hétéroscédasticité construite (variance croissante avec x)."""
    np.random.seed(123)
    n = 200
    x = np.linspace(1, 10, n)
    # Variance proportionnelle à x (hétéroscédasticité)
    y = 2.0 * x + np.random.randn(n) * x * 0.5
    df = pd.DataFrame({"y": y, "x": x})
    formula = "y ~ x"
    model = sm.OLS.from_formula(formula, data=df)
    return model.fit()


@pytest.fixture
def ols_result_autocorrelated():
    """Résultat OLS avec autocorrélation construite (AR1)."""
    np.random.seed(456)
    n = 200
    x = np.random.randn(n)
    # Erreurs AR(1) avec rho = 0.6
    eps = np.zeros(n)
    eps[0] = np.random.randn()
    for i in range(1, n):
        eps[i] = 0.6 * eps[i-1] + np.random.randn() * 0.5
    y = 2.0 * x + eps
    df = pd.DataFrame({"y": y, "x": x})
    formula = "y ~ x"
    model = sm.OLS.from_formula(formula, data=df)
    return model.fit()


@pytest.fixture
def glm_poisson_overdispersed():
    """Résultat GLM Poisson avec surdispersion construite."""
    np.random.seed(789)
    n = 150
    x = np.random.randn(n)
    # Vraie moyenne
    mu = np.exp(0.5 + 0.3 * x)
    # Surdispersion: variance = phi * mu avec phi = 3
    y = np.random.negative_binomial(n=1/3, p=1/(1+3*mu))  # NB avec overdispersion
    df = pd.DataFrame({"y": y, "x": x})
    formula = "y ~ x"
    model = sm.GLM.from_formula(formula, data=df, family=sm.families.Poisson())
    return model.fit()


@pytest.fixture
def non_converged_result():
    """Simule un résultat non convergé."""
    class FakeResult:
        converged = False
        mle_retvals = {"converged": False, "iterations": 100}
    return FakeResult()


class TestCheckHeteroscedasticity:
    def test_no_finding_on_clean_model(self, ols_result_clean):
        """Modèle propre ne doit pas déclencher HETEROSCEDASTICITY."""
        findings = check_heteroscedasticity(ols_result_clean)
        hetero_findings = [f for f in findings if f.code == "HETEROSCEDASTICITY"]
        assert len(hetero_findings) == 0

    def test_finding_on_heteroscedastic_model(self, ols_result_heteroscedastic):
        """Modèle hétéroscédastique doit déclencher HETEROSCEDASTICITY (Breusch-Pagan et/ou White)."""
        findings = check_heteroscedasticity(ols_result_heteroscedastic)
        hetero_findings = [f for f in findings if f.code == "HETEROSCEDASTICITY"]
        assert len(hetero_findings) >= 1
        assert any(f.severity == Severity.PROBABLE_ISSUE for f in hetero_findings)
        # Vérifier les détails
        for f in hetero_findings:
            assert "test" in f.details
            assert "statistic" in f.details
            assert "p_value" in f.details


class TestCheckResidualNormality:
    def test_no_finding_on_clean_model(self, ols_result_clean):
        """Modèle propre ne doit pas déclencher NON_NORMAL_DISTRIBUTION."""
        findings = check_residual_normality(ols_result_clean)
        normal_findings = [f for f in findings if f.code == "NON_NORMAL_DISTRIBUTION"]
        # Peut y avoir le warning info pour n > 5000, mais pas WARNING/PROBABLE_ISSUE
        warning_findings = [f for f in normal_findings if f.severity in (Severity.WARNING, Severity.PROBABLE_ISSUE)]
        assert len(warning_findings) == 0

    def test_information_for_large_n(self):
        """Pour n > 5000, doit émettre INFORMATION sur hypersensibilité Shapiro."""
        np.random.seed(999)
        n = 6000
        x = np.random.randn(n)
        y = 2.0 * x + np.random.randn(n) * 0.5
        df = pd.DataFrame({"y": y, "x": x})
        model = sm.OLS.from_formula("y ~ x", data=df)
        result = model.fit()
        
        findings = check_residual_normality(result)
        info_findings = [f for f in findings if f.code == "NON_NORMAL_DISTRIBUTION" and f.severity == Severity.INFORMATION]
        assert len(info_findings) >= 1
        assert "shapiro_wilk_skipped_for_large_n" in info_findings[0].details.get("note", "")


class TestCheckAutocorrelation:
    def test_no_finding_on_clean_model(self, ols_result_clean):
        """Modèle propre ne doit pas déclencher AUTOCORRELATED_RESIDUALS."""
        findings = check_autocorrelation(ols_result_clean)
        auto_findings = [f for f in findings if f.code == "AUTOCORRELATED_RESIDUALS"]
        assert len(auto_findings) == 0

    def test_finding_on_positive_autocorrelation(self, ols_result_autocorrelated):
        """Autocorrélation positive doit déclencher AUTOCORRELATED_RESIDUALS."""
        findings = check_autocorrelation(ols_result_autocorrelated)
        auto_findings = [f for f in findings if f.code == "AUTOCORRELATED_RESIDUALS"]
        assert len(auto_findings) >= 1
        assert auto_findings[0].severity == Severity.PROBABLE_ISSUE
        assert auto_findings[0].details["direction"] == "positive"
        assert auto_findings[0].details["statistic"] < 1.5


class TestCheckOverdispersion:
    def test_no_finding_on_non_count_model(self, ols_result_clean):
        """Modèle non-comptage (OLS) ne doit pas déclencher OVERDISPERSION."""
        findings = check_overdispersion(ols_result_clean)
        over_findings = [f for f in findings if f.code == "OVERDISPERSION"]
        assert len(over_findings) == 0

    def test_finding_on_overdispersed_poisson(self, glm_poisson_overdispersed):
        """Poisson surdispersé doit déclencher OVERDISPERSION."""
        findings = check_overdispersion(glm_poisson_overdispersed)
        over_findings = [f for f in findings if f.code == "OVERDISPERSION"]
        assert len(over_findings) >= 1
        assert over_findings[0].severity in (Severity.PROBABLE_ISSUE, Severity.CERTAIN_ISSUE)
        assert "dispersion_ratio" in over_findings[0].details


class TestCheckConvergence:
    def test_no_finding_on_converged_model(self, ols_result_clean):
        """Modèle convergé ne doit pas déclencher NONCONVERGENCE."""
        findings = check_convergence(ols_result_clean)
        conv_findings = [f for f in findings if f.code == "NONCONVERGENCE"]
        assert len(conv_findings) == 0

    def test_finding_on_non_converged_model(self, non_converged_result):
        """Modèle non convergé doit déclencher NONCONVERGENCE."""
        findings = check_convergence(non_converged_result)
        conv_findings = [f for f in findings if f.code == "NONCONVERGENCE"]
        assert len(conv_findings) >= 1
        assert conv_findings[0].severity == Severity.CERTAIN_ISSUE


class TestRunAllRegressionDiagnostics:
    def test_combined_on_clean_model(self, ols_result_clean):
        """Tous diagnostics sur modèle propre = peu ou pas de findings."""
        findings = run_all_regression_diagnostics(ols_result_clean)
        # Filtrer les INFORMATION (ex: grand échantillon)
        significant = [f for f in findings if f.severity in (Severity.WARNING, Severity.PROBABLE_ISSUE, Severity.CERTAIN_ISSUE)]
        assert len(significant) == 0

    def test_combined_on_problematic_model(self, ols_result_heteroscedastic):
        """Tous diagnostics sur modèle problématique = findings attendus."""
        findings = run_all_regression_diagnostics(ols_result_heteroscedastic)
        codes = {f.code for f in findings}
        assert "HETEROSCEDASTICITY" in codes