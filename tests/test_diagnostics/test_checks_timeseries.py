"""Tests diagnostics des séries temporelles (Phase 22)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.diagnostics.checks_timeseries import (
    check_arima_convergence,
    check_cointegration,
    check_exponential_smoothing_convergence,
    check_residual_autocorrelation,
    check_stationarity,
    check_var_stability,
    check_vecm_stability,
)
from app.diagnostics.models import Severity
from app.errors import InvalidMethodInputError


def test_convergence_diagnostic_silent_when_converged() -> None:
    fit = SimpleNamespace(mle_retvals={"converged": True, "status": 0})
    assert check_exponential_smoothing_convergence(fit) == []


def test_convergence_diagnostic_certain_issue_when_failed() -> None:
    fit = SimpleNamespace(mle_retvals={"converged": False, "status": 2})
    findings = check_exponential_smoothing_convergence(fit)
    assert len(findings) == 1
    finding = findings[0]
    assert finding.code == "NONCONVERGENCE"
    assert finding.severity == Severity.CERTAIN_ISSUE
    assert finding.details["converged"] is False
    assert finding.details["status"] == "2"


def test_convergence_diagnostic_probable_issue_on_warning() -> None:
    fit = SimpleNamespace(mle_retvals={"success": True})
    findings = check_exponential_smoothing_convergence(
        fit, optimization_warnings=["Optimization failed to converge."]
    )
    assert len(findings) == 1
    finding = findings[0]
    assert finding.code == "NONCONVERGENCE"
    assert finding.severity == Severity.PROBABLE_ISSUE
    assert finding.details["warnings"] == ["Optimization failed to converge."]


def test_convergence_diagnostic_with_non_dict_retvals_failed() -> None:
    fit = SimpleNamespace(mle_retvals=SimpleNamespace(success=False, status=1))
    findings = check_exponential_smoothing_convergence(fit)
    assert len(findings) == 1
    assert findings[0].code == "NONCONVERGENCE"
    assert findings[0].severity == Severity.CERTAIN_ISSUE


# ============================================================================
# T22.2 — NON_STATIONARY_SERIES
# ============================================================================


def test_stationarity_adf_non_stationary_triggers_finding() -> None:
    findings = check_stationarity(
        p_value=0.42,
        test="adf",
        null_hypothesis="unit_root",
        variable="serie",
    )
    assert len(findings) == 1
    finding = findings[0]
    assert finding.code == "NON_STATIONARY_SERIES"
    assert finding.severity == Severity.PROBABLE_ISSUE
    assert finding.details["test"] == "adf"
    assert finding.details["p_value"] == 0.42
    assert finding.details["alpha"] == 0.05
    assert finding.details["null_hypothesis"] == "unit_root"
    assert finding.details["variable"] == "serie"


def test_stationarity_adf_stationary_returns_no_finding() -> None:
    assert (
        check_stationarity(
            p_value=0.01,
            test="adf",
            null_hypothesis="unit_root",
            variable="serie",
        )
        == []
    )


def test_stationarity_kpss_rejects_stationarity() -> None:
    findings = check_stationarity(
        p_value=0.01,
        test="kpss",
        null_hypothesis="stationarity",
        variable="serie",
        extra_details={"statistic": 1.15},
    )
    assert len(findings) == 1
    assert findings[0].code == "NON_STATIONARY_SERIES"
    assert findings[0].details["null_hypothesis"] == "stationarity"
    assert findings[0].details["statistic"] == 1.15


def test_stationarity_kpss_stationary_returns_no_finding() -> None:
    assert (
        check_stationarity(
            p_value=0.3,
            test="kpss",
            null_hypothesis="stationarity",
        )
        == []
    )


def test_stationarity_ignores_non_finite_p_value() -> None:
    assert (
        check_stationarity(
            p_value=float("nan"),
            test="adf",
            null_hypothesis="unit_root",
        )
        == []
    )
    assert (
        check_stationarity(
            p_value=float("inf"),
            test="kpss",
            null_hypothesis="stationarity",
        )
        == []
    )


def test_stationarity_threshold_is_strict() -> None:
    assert (
        check_stationarity(
            p_value=0.05,
            test="adf",
            null_hypothesis="unit_root",
        )
        != []
    )
    assert (
        check_stationarity(
            p_value=0.05,
            test="kpss",
            null_hypothesis="stationarity",
        )
        == []
    )


def test_stationarity_rejects_invalid_null_hypothesis() -> None:
    with pytest.raises(InvalidMethodInputError, match="null_hypothesis"):
        check_stationarity(0.2, "adf", "unknown")


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.5])
def test_stationarity_rejects_invalid_alpha(alpha: float) -> None:
    with pytest.raises(InvalidMethodInputError, match="alpha"):
        check_stationarity(0.2, "adf", "unit_root", alpha=alpha)


def test_cointegration_engle_granger_no_cointegration_triggers_finding() -> None:
    findings = check_cointegration(
        method="engle_granger",
        p_value=0.4,
        n_variables=2,
        variables=["y", "x"],
    )
    assert len(findings) == 1
    finding = findings[0]
    assert finding.code == "NON_STATIONARY_SERIES"
    assert finding.severity == Severity.PROBABLE_ISSUE
    assert finding.details["method"] == "engle_granger"
    assert finding.details["p_value"] == 0.4
    assert finding.details["variables"] == ["y", "x"]


def test_cointegration_engle_granger_cointegration_returns_no_finding() -> None:
    assert check_cointegration(method="engle_granger", p_value=0.01) == []


def test_cointegration_johansen_null_rank_triggers_finding() -> None:
    findings = check_cointegration(
        method="johansen",
        rank=0,
        n_variables=3,
        variables=["y", "x", "rw"],
    )
    assert len(findings) == 1
    assert findings[0].code == "NON_STATIONARY_SERIES"
    assert findings[0].details["rank"] == 0


def test_cointegration_johansen_positive_rank_returns_no_finding() -> None:
    assert check_cointegration(method="johansen", rank=1) == []


def test_cointegration_rejects_invalid_method() -> None:
    with pytest.raises(InvalidMethodInputError, match="method"):
        check_cointegration(method="unknown", p_value=0.2)


def test_cointegration_requires_expected_parameters() -> None:
    with pytest.raises(InvalidMethodInputError, match="p-value"):
        check_cointegration(method="engle_granger")
    with pytest.raises(InvalidMethodInputError, match="rang"):
        check_cointegration(method="johansen")


# ============================================================================
# T22.3 — ARIMA : convergence et Ljung-Box (AUTOCORRELATED_RESIDUALS)
# ============================================================================


def test_arima_convergence_failure_triggers_certain_issue() -> None:
    fit = SimpleNamespace(
        mle_retvals={"converged": False, "status": 2}
    )
    findings = check_arima_convergence(fit)
    assert len(findings) == 1
    finding = findings[0]
    assert finding.code == "NONCONVERGENCE"
    assert finding.severity == Severity.CERTAIN_ISSUE
    assert finding.details["model"] == "arima"
    assert finding.details["converged"] is False
    assert finding.details["status"] == "2"


def test_arima_convergence_warnings_trigger_probable_issue() -> None:
    fit = SimpleNamespace(mle_retvals={"converged": True})
    findings = check_arima_convergence(fit, ["optimisation lente"])
    assert len(findings) == 1
    assert findings[0].code == "NONCONVERGENCE"
    assert findings[0].severity == Severity.PROBABLE_ISSUE
    assert findings[0].details["warnings"] == ["optimisation lente"]


def test_arima_convergence_ok_returns_no_finding() -> None:
    fit = SimpleNamespace(mle_retvals={"converged": True})
    assert check_arima_convergence(fit) == []


def test_residual_autocorrelation_triggers_finding() -> None:
    findings = check_residual_autocorrelation(
        statistic=28.32,
        p_value=0.0002,
        lags=9,
        model_df=2,
        variable="value",
    )
    assert len(findings) == 1
    finding = findings[0]
    assert finding.code == "AUTOCORRELATED_RESIDUALS"
    assert finding.severity == Severity.PROBABLE_ISSUE
    assert finding.details == {
        "test": "ljung_box",
        "statistic": 28.32,
        "p_value": 0.0002,
        "lags": 9,
        "model_df": 2,
        "alpha": 0.05,
        "variable": "value",
    }
    assert "Ljung-Box" in finding.message


def test_residual_autocorrelation_not_significant_returns_no_finding() -> None:
    assert (
        check_residual_autocorrelation(
            statistic=4.2, p_value=0.88, lags=9, model_df=1
        )
        == []
    )
    assert (
        check_residual_autocorrelation(
            statistic=4.2, p_value=0.05, lags=9, model_df=1
        )
        == []
    )


def test_residual_autocorrelation_non_finite_returns_no_finding() -> None:
    assert (
        check_residual_autocorrelation(
            statistic=float("nan"), p_value=0.01, lags=9, model_df=1
        )
        == []
    )
    assert (
        check_residual_autocorrelation(
            statistic=1.0, p_value=float("inf"), lags=9, model_df=1
        )
        == []
    )


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.5])
def test_residual_autocorrelation_rejects_invalid_alpha(alpha: float) -> None:
    with pytest.raises(InvalidMethodInputError, match="alpha"):
        check_residual_autocorrelation(
            statistic=1.0, p_value=0.01, lags=9, model_df=1, alpha=alpha
        )


@pytest.mark.parametrize("lags", [0, -1, 1.5, True])
def test_residual_autocorrelation_rejects_invalid_lags(lags: object) -> None:
    with pytest.raises(InvalidMethodInputError, match="lags"):
        check_residual_autocorrelation(
            statistic=1.0,
            p_value=0.01,
            lags=lags,  # type: ignore[arg-type]
            model_df=1,
        )


@pytest.mark.parametrize("model_df", [-1, 1.5, True])
def test_residual_autocorrelation_rejects_invalid_model_df(
    model_df: object,
) -> None:
    with pytest.raises(InvalidMethodInputError, match="model_df"):
        check_residual_autocorrelation(
            statistic=1.0,
            p_value=0.01,
            lags=9,
            model_df=model_df,  # type: ignore[arg-type]
        )


# ============================================================================
# T22.4 — VAR / VECM : stabilité
# ============================================================================


def test_var_stability_stable_returns_no_finding() -> None:
    assert check_var_stability(is_stable=True, roots_modulus=[0.5, 0.2]) == []


def test_var_stability_unstable_triggers_non_stationary_series() -> None:
    findings = check_var_stability(
        is_stable=False,
        roots_modulus=[1.05, 0.4],
        variables=["cause", "effect"],
    )
    assert len(findings) == 1
    finding = findings[0]
    assert finding.code == "NON_STATIONARY_SERIES"
    assert finding.severity == Severity.PROBABLE_ISSUE
    assert finding.details == {
        "model": "var",
        "stable": False,
        "roots_modulus": [1.05, 0.4],
        "variables": ["cause", "effect"],
    }
    assert "VAR" in finding.message
    assert "instable" in finding.message


def test_var_stability_unstable_without_variables_uses_none() -> None:
    findings = check_var_stability(is_stable=False, roots_modulus=[1.2])
    assert len(findings) == 1
    assert findings[0].details["variables"] is None
    assert findings[0].details["roots_modulus"] == [1.2]


def test_vecm_stability_conforming_returns_no_finding() -> None:
    assert (
        check_vecm_stability(
            n_unit_roots=1,
            expected_unit_roots=1,
            n_explosive_roots=0,
            roots_modulus=[1.0, 0.4, 0.3],
        )
        == []
    )


def test_vecm_stability_wrong_unit_root_count_triggers_finding() -> None:
    findings = check_vecm_stability(
        n_unit_roots=2,
        expected_unit_roots=1,
        n_explosive_roots=0,
        roots_modulus=[1.0, 1.0, 0.4],
    )
    assert len(findings) == 1
    finding = findings[0]
    assert finding.code == "NON_STATIONARY_SERIES"
    assert finding.severity == Severity.PROBABLE_ISSUE
    assert finding.details["model"] == "vecm"
    assert finding.details["stable"] is False
    assert finding.details["n_unit_roots"] == 2
    assert finding.details["expected_unit_roots"] == 1
    assert finding.details["n_explosive_roots"] == 0
    assert finding.details["roots_modulus"] == [1.0, 1.0, 0.4]
    assert "2 racine(s) unitaire(s)" in finding.message


def test_vecm_stability_explosive_root_triggers_finding() -> None:
    findings = check_vecm_stability(
        n_unit_roots=1,
        expected_unit_roots=1,
        n_explosive_roots=1,
        roots_modulus=[1.2, 1.0, 0.4],
    )
    assert len(findings) == 1
    finding = findings[0]
    assert finding.code == "NON_STATIONARY_SERIES"
    assert finding.details["n_explosive_roots"] == 1
    assert "explosive" in finding.message
    assert "1 racine(s) explosive(s)" in finding.message


@pytest.mark.parametrize(
    ("argument", "value"),
    [
        ("n_unit_roots", -1),
        ("n_unit_roots", 1.5),
        ("n_unit_roots", True),
        ("expected_unit_roots", -1),
        ("expected_unit_roots", 1.5),
        ("n_explosive_roots", -1),
        ("n_explosive_roots", True),
    ],
)
def test_vecm_stability_rejects_invalid_count(
    argument: str, value: object
) -> None:
    kwargs: dict[str, object] = {
        "n_unit_roots": 1,
        "expected_unit_roots": 1,
        "n_explosive_roots": 0,
    }
    kwargs[argument] = value
    with pytest.raises(InvalidMethodInputError, match=argument):
        check_vecm_stability(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("tolerance", [0.0, -1e-5, float("nan")])
def test_vecm_stability_rejects_invalid_tolerance(tolerance: float) -> None:
    with pytest.raises(InvalidMethodInputError, match="tolerance"):
        check_vecm_stability(
            n_unit_roots=1,
            expected_unit_roots=1,
            n_explosive_roots=0,
            tolerance=tolerance,
        )


def test_vecm_stability_rejects_nonpositive_expected_roots() -> None:
    with pytest.raises(InvalidMethodInputError, match="expected_unit_roots"):
        check_vecm_stability(
            n_unit_roots=0,
            expected_unit_roots=0,
            n_explosive_roots=0,
        )
