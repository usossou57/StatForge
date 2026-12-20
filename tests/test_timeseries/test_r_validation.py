"""Validation croisée des méthodes de séries temporelles contre R (Phase 22).

Les références R sont stockées dans ``tests/benchmarks/<method_id>.json`` et
produites par les scripts ``tests/benchmarks/<method_id>.R`` (V2 §6.3 et §7.5).
Aucune valeur n'est recalculée lors de l'exécution des tests.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from app.statistics.registry import get_method
from app.timeseries.arima import run_arima
from app.timeseries.decomposition import run_holt_winters, run_stl_decomposition
from app.timeseries.garch import run_garch
from app.timeseries.statespace import run_local_level_model, run_unobserved_components
from app.timeseries.stationarity import (
    run_adf_test,
    run_cointegration_test,
    run_granger_causality,
    run_kpss_test,
)
from app.timeseries.var import run_var, run_vecm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = PROJECT_ROOT / "tests" / "benchmarks"
DATA_PATH = BENCHMARK_DIR / "data" / "timeseries_demo.csv"
MULTIVARIATE_DATA_PATH = BENCHMARK_DIR / "data" / "timeseries_multivariate.csv"
GARCH_DATA_PATH = BENCHMARK_DIR / "data" / "timeseries_garch.csv"
STATESPACE_DATA_PATH = BENCHMARK_DIR / "data" / "timeseries_statespace.csv"

METHOD_IDS = [
    "stl_decomposition",
    "holt_winters",
    "adf_test",
    "kpss_test",
    "cointegration_test",
    "granger_causality",
    "arima",
    "var",
    "vecm",
    "garch",
    "local_level_model",
    "unobserved_components",
]


def _load_benchmark(method_id: str) -> dict[str, Any]:
    path = BENCHMARK_DIR / f"{method_id}.json"
    assert path.exists(), f"Référence R absente : {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def _assert_close(actual: float, expected: float, rtol: float, label: str) -> None:
    assert math.isclose(float(actual), float(expected), rel_tol=rtol, abs_tol=1e-14), (
        f"{label} : {actual!r} != {expected!r} (rtol={rtol})"
    )


@pytest.fixture(scope="module")
def r_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])
    return df


@pytest.fixture(scope="module")
def r_multivariate_dataset() -> pd.DataFrame:
    df = pd.read_csv(MULTIVARIATE_DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])
    return df

@pytest.fixture(scope="module")
def r_garch_dataset() -> pd.DataFrame:
    df = pd.read_csv(GARCH_DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])
    return df


@pytest.fixture(scope="module")
def r_statespace_dataset() -> pd.DataFrame:
    df = pd.read_csv(STATESPACE_DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])
    return df



@pytest.mark.parametrize("method_id", METHOD_IDS)
def test_r_benchmark_schema_and_files(method_id: str) -> None:
    payload = _load_benchmark(method_id)

    required_keys = {
        "method_id",
        "dataset",
        "r_version",
        "r_function",
        "r_script",
        "params",
        "expected",
        "rtol",
        "tolerance_rationale",
    }
    assert required_keys.issubset(payload)
    assert payload["method_id"] == method_id
    assert payload.get("rtol", 0) > 0
    assert str(payload["tolerance_rationale"]).strip()
    assert "R version" in payload["r_version"]

    dataset_path = PROJECT_ROOT / payload["dataset"]
    script_path = PROJECT_ROOT / payload["r_script"]
    assert dataset_path.exists()
    assert script_path.exists()

    r_function_name = payload["r_function"].split("::")[-1]
    assert r_function_name in script_path.read_text(encoding="utf-8")

    spec, _ = get_method(method_id)
    assert spec.r_reference is not None
    assert payload["r_function"] in spec.r_reference


def test_stl_decomposition_matches_r(r_dataset: pd.DataFrame) -> None:
    reference = _load_benchmark("stl_decomposition")
    expected = reference["expected"]
    params = reference["params"]
    rtol = float(reference["rtol"])

    result = run_stl_decomposition(
        r_dataset, params["time"], params["value"], params["period"]
    )
    rows = result.model_metrics["tables"]["decomposition"]
    actual = {
        "trend": [row["trend"] for row in rows],
        "seasonal": [row["seasonal"] for row in rows],
        "residual": [row["residual"] for row in rows],
    }
    for component in ("trend", "seasonal", "residual"):
        np.testing.assert_allclose(
            actual[component],
            expected[component],
            rtol=rtol,
            atol=1e-12,
        )


def test_holt_winters_matches_r(r_dataset: pd.DataFrame) -> None:
    reference = _load_benchmark("holt_winters")
    expected = reference["expected"]
    params = reference["params"]
    rtol = float(reference["rtol"])

    result = run_holt_winters(
        r_dataset,
        params["time"],
        params["value"],
        params["seasonal_periods"],
        params["trend"],
        params["seasonal"],
    )
    rows = result.model_metrics["tables"]["fitted_values"]
    fitted = [row["fitted"] for row in rows]
    assert len(fitted) == len(expected["fitted"])
    np.testing.assert_allclose(
        fitted,
        expected["fitted"],
        rtol=rtol,
        atol=1e-12,
    )


def test_adf_test_matches_r(r_multivariate_dataset: pd.DataFrame) -> None:
    reference = _load_benchmark("adf_test")
    expected = reference["expected"]
    params = reference["params"]
    rtol = float(reference["rtol"])
    autolag = None if params["autolag"] == "none" else params["autolag"]

    result = run_adf_test(
        r_multivariate_dataset,
        params["time"],
        params["value"],
        regression=params["regression"],
        maxlag=params["maxlag"],
        autolag=autolag,
    )
    _assert_close(
        result.estimates["statistic"],
        expected["statistic"],
        rtol,
        "statistique ADF",
    )
    assert result.estimates["n_lags"] == expected["lag_order"]

    # Les p-values diffèrent (table finie de tseries vs surface de MacKinnon
    # dans statsmodels) : on vérifie uniquement l'accord de la décision à 5 %.
    r_rejects = expected["decision_r_5pct"] == "reject_unit_root"
    assert (result.estimates["p_value"] < 0.05) == r_rejects
    has_non_stationary = any(
        finding.code == "NON_STATIONARY_SERIES"
        for finding in result.diagnostics
    )
    assert has_non_stationary == (not r_rejects)


def test_kpss_test_matches_r(r_multivariate_dataset: pd.DataFrame) -> None:
    reference = _load_benchmark("kpss_test")
    expected = reference["expected"]
    params = reference["params"]
    rtol = float(reference["rtol"])

    result = run_kpss_test(
        r_multivariate_dataset,
        params["time"],
        params["value"],
        regression=params["regression"],
        nlags=params["nlags"],
    )
    _assert_close(
        result.estimates["statistic"],
        expected["statistic"],
        rtol,
        "statistique KPSS",
    )
    _assert_close(
        result.estimates["p_value"],
        expected["p_value"],
        rtol,
        "p-value KPSS",
    )
    assert result.estimates["n_lags"] == expected["lag_order"]
    has_non_stationary = any(
        finding.code == "NON_STATIONARY_SERIES"
        for finding in result.diagnostics
    )
    assert has_non_stationary == (expected["decision_r_5pct"] == "reject_stationarity")


def test_cointegration_test_matches_r(
    r_multivariate_dataset: pd.DataFrame,
) -> None:
    reference = _load_benchmark("cointegration_test")
    expected = reference["expected"]
    params = reference["params"]
    rtol = float(reference["rtol"])

    johansen_params = params["johansen"]
    johansen_result = run_cointegration_test(
        r_multivariate_dataset,
        johansen_params["time"],
        johansen_params["variables"],
        method=johansen_params["method"],
        trend=johansen_params["trend"],
        k_ar_diff=johansen_params["k_ar_diff"],
    )
    rows = johansen_result.model_metrics["tables"]["johansen"]
    trace_actual = [row["trace_statistic"] for row in rows]
    eigen_actual = [row["max_eigen_statistic"] for row in rows]
    np.testing.assert_allclose(
        trace_actual,
        expected["johansen"]["trace_statistic"],
        rtol=rtol,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        eigen_actual,
        expected["johansen"]["max_eigen_statistic"],
        rtol=rtol,
        atol=1e-12,
    )
    assert (
        johansen_result.estimates["cointegration_rank"]
        == expected["johansen"]["cointegration_rank"]
    )
    # Les valeurs critiques proviennent de tables différentes (MacKinnon et
    # al. 1996 côté statsmodels, Osterwald-Lenum 1992 côté urca) : elles sont
    # stockées pour documentation et ne sont pas comparées numériquement.
    assert "johansen_trace_10_5_1" in reference["r_critical_values_documentation"]
    assert "johansen_eigen_10_5_1" in reference["r_critical_values_documentation"]

    eg_params = params["engle_granger"]
    eg_autolag = None if eg_params["autolag"] == "none" else eg_params["autolag"]
    eg_result = run_cointegration_test(
        r_multivariate_dataset,
        eg_params["time"],
        eg_params["variables"],
        method=eg_params["method"],
        trend=eg_params["trend"],
        maxlag=eg_params["maxlag"],
        autolag=eg_autolag,
    )
    _assert_close(
        eg_result.estimates["statistic"],
        expected["engle_granger"]["statistic"],
        rtol,
        "statistique Engle-Granger",
    )
    # La p-value EG de statsmodels repose sur MacKinnon (1994, 2010) ; urca ne
    # fournit pas de p-value de cointégration pour ce test.
    assert eg_result.estimates["p_value"] < 0.05
    assert eg_result.diagnostics == []


def test_granger_causality_matches_r(
    r_multivariate_dataset: pd.DataFrame,
) -> None:
    reference = _load_benchmark("granger_causality")
    expected = reference["expected"]
    params = reference["params"]
    rtol = float(reference["rtol"])

    result = run_granger_causality(
        r_multivariate_dataset,
        params["time"],
        params["cause"],
        params["effect"],
        max_lag=params["max_lag"],
    )
    rows = result.model_metrics["tables"]["granger_tests"]
    assert len(rows) == params["max_lag"]
    for row in rows:
        key = f"lag_{row['lag']}"
        _assert_close(
            row["f_statistic"],
            expected[key]["f_statistic"],
            rtol,
            f"statistique F de Granger ({key})",
        )
        _assert_close(
            row["p_value"],
            expected[key]["p_value"],
            rtol,
            f"p-value de Granger ({key})",
        )


def test_arima_matches_r(r_dataset: pd.DataFrame) -> None:
    reference = _load_benchmark("arima")
    params = reference["params"]
    expected_by_scenario = reference["expected"]
    rtol = float(reference["rtol"])

    def check_coefficients(
        result_estimates: dict[str, float],
        expected_coefficients: dict[str, float],
        scenario: str,
    ) -> None:
        for name, expected_value in expected_coefficients.items():
            assert name in result_estimates, f"{scenario} : coefficient {name} absent"
            _assert_close(
                result_estimates[name],
                expected_value,
                rtol,
                f"{scenario} coefficient {name}",
            )

    def check_metrics(
        result_metrics: dict[str, Any],
        expected: dict[str, Any],
        scenario: str,
    ) -> None:
        _assert_close(
            result_metrics["log_likelihood"],
            expected["log_likelihood"],
            rtol,
            f"{scenario} log-vraisemblance",
        )
        _assert_close(
            result_metrics["aic"],
            expected["aic"],
            rtol,
            f"{scenario} AIC",
        )
        _assert_close(
            result_metrics["bic"],
            expected["bic"],
            rtol,
            f"{scenario} BIC",
        )

    # 1. ARIMA(1,1,1)
    p_arima = params["arima"]
    expected_arima = expected_by_scenario["arima"]
    result_arima = run_arima(
        r_dataset,
        p_arima["time"],
        p_arima["value"],
        order=p_arima["order"],
        seasonal_order=p_arima["seasonal_order"],
        exog=p_arima["exog"],
    )
    check_coefficients(
        result_arima.estimates, expected_arima["coefficients"], "arima"
    )
    check_metrics(result_arima.model_metrics, expected_arima, "arima")
    lb_expected = expected_arima["ljung_box"]
    lb_actual = result_arima.model_metrics["ljung_box"]
    assert lb_actual["lags"] == lb_expected["lags"]
    assert lb_actual["model_df"] == lb_expected["model_df"]
    _assert_close(
        lb_actual["statistic"],
        lb_expected["statistic"],
        rtol,
        "arima Ljung-Box statistique",
    )
    _assert_close(
        lb_actual["p_value"],
        lb_expected["p_value"],
        rtol,
        "arima Ljung-Box p-value",
    )

    # 2. SARIMAX(1,1,1) avec covariable exogène déterministe xreg.
    p_sarimax = params["sarimax"]
    expected_sarimax = expected_by_scenario["sarimax"]
    df_sarimax = r_dataset.copy()
    t = np.arange(len(df_sarimax), dtype=float)
    df_sarimax["xreg"] = np.sin(2.0 * np.pi * t / 12.0)
    exog_param = p_sarimax["exog"]
    exog_names = [exog_param] if isinstance(exog_param, str) else exog_param
    result_sarimax = run_arima(
        df_sarimax,
        p_sarimax["time"],
        p_sarimax["value"],
        order=p_sarimax["order"],
        seasonal_order=p_sarimax["seasonal_order"],
        exog=exog_names,
    )
    check_coefficients(
        result_sarimax.estimates,
        expected_sarimax["coefficients"],
        "sarimax",
    )
    check_metrics(result_sarimax.model_metrics, expected_sarimax, "sarimax")
    lb_expected = expected_sarimax["ljung_box"]
    lb_actual = result_sarimax.model_metrics["ljung_box"]
    assert lb_actual["lags"] == lb_expected["lags"]
    assert lb_actual["model_df"] == lb_expected["model_df"]
    _assert_close(
        lb_actual["statistic"],
        lb_expected["statistic"],
        rtol,
        "sarimax Ljung-Box statistique",
    )
    _assert_close(
        lb_actual["p_value"],
        lb_expected["p_value"],
        rtol,
        "sarimax Ljung-Box p-value",
    )

    # 3. SARIMA(1,1,0)(0,1,0)[12] : le Ljung-Box est documenté mais non
    # comparé numériquement (état initial du filtre légèrement différent).
    p_sarima = params["sarima"]
    expected_sarima = expected_by_scenario["sarima"]
    result_sarima = run_arima(
        r_dataset,
        p_sarima["time"],
        p_sarima["value"],
        order=p_sarima["order"],
        seasonal_order=p_sarima["seasonal_order"],
        exog=p_sarima["exog"],
    )
    check_coefficients(
        result_sarima.estimates, expected_sarima["coefficients"], "sarima"
    )
    check_metrics(result_sarima.model_metrics, expected_sarima, "sarima")
    assert "ljung_box_documentation" in expected_sarima
    lb_sarima = result_sarima.model_metrics["ljung_box"]
    assert math.isfinite(lb_sarima["statistic"])
    assert math.isfinite(lb_sarima["p_value"])
    assert lb_sarima["lags"] == expected_sarima["ljung_box_documentation"]["lags"]
    assert (
        lb_sarima["model_df"]
        == expected_sarima["ljung_box_documentation"]["model_df"]
    )


def test_var_matches_r(r_multivariate_dataset: pd.DataFrame) -> None:
    reference = _load_benchmark("var")
    expected = reference["expected"]
    params = reference["params"]
    rtol = float(reference["rtol"])

    result = run_var(
        r_multivariate_dataset,
        params["time"],
        params["variables"],
        params["max_lag"],
    )

    for name in ("coefficients", "standard_errors", "p_values"):
        expected_values = expected[name]
        assert set(expected_values) <= set(result.estimates)
        for key, expected_value in expected_values.items():
            if name == "coefficients":
                actual_value = result.estimates[key]
            elif name == "standard_errors":
                actual_value = result.standard_errors[key]
            else:
                actual_value = result.p_values[key]
            _assert_close(actual_value, expected_value, rtol, f"var {name} {key}")

    metrics = result.model_metrics
    for metric in ("log_likelihood", "aic", "bic"):
        _assert_close(metrics[metric], expected[metric], rtol, f"var {metric}")

    np.testing.assert_allclose(
        [root["modulus"] for root in metrics["roots"]],
        expected["roots_modulus"],
        rtol=rtol,
        atol=1e-12,
    )

    actual_cov = metrics["residual_covariance"]
    for row_name, row in expected["residual_covariance"].items():
        for column_name, expected_value in row.items():
            _assert_close(
                actual_cov[row_name][column_name],
                expected_value,
                rtol,
                f"var covariance {row_name}/{column_name}",
            )

    for variable, expected_lb in expected["ljung_box"].items():
        actual_lb = metrics["ljung_box"][variable]
        assert actual_lb["lags"] == expected_lb["lags"]
        assert actual_lb["model_df"] == expected_lb["model_df"]
        _assert_close(
            actual_lb["statistic"],
            expected_lb["statistic"],
            rtol,
            f"var Ljung-Box {variable} statistique",
        )
        _assert_close(
            actual_lb["p_value"],
            expected_lb["p_value"],
            rtol,
            f"var Ljung-Box {variable} p-value",
        )

    expected_portmanteau = expected["portmanteau"]
    actual_portmanteau = metrics["whiteness"]
    assert actual_portmanteau["lags"] == expected_portmanteau["lags"]
    assert actual_portmanteau["df"] == expected_portmanteau["df"]
    _assert_close(
        actual_portmanteau["statistic"],
        expected_portmanteau["statistic"],
        rtol,
        "var Portmanteau statistique",
    )
    _assert_close(
        actual_portmanteau["p_value"],
        expected_portmanteau["p_value"],
        rtol,
        "var Portmanteau p-value",
    )

    tables = metrics["tables"]
    for table_name, expected_key in (
        ("irf", "irf_non_orthogonalized"),
        ("irf_orthogonalized", "irf_orthogonalized"),
    ):
        actual_lookup = {
            (row["horizon"], row["impulse"], row["response"]): row["value"]
            for row in tables[table_name]
        }
        for impulse, responses in expected[expected_key].items():
            for response, expected_values in responses.items():
                actual_values = [
                    actual_lookup[(horizon, impulse, response)]
                    for horizon in range(len(expected_values))
                ]
                np.testing.assert_allclose(
                    actual_values,
                    expected_values,
                    rtol=rtol,
                    atol=1e-12,
                    err_msg=f"var {table_name} {impulse}->{response}",
                )


def test_vecm_matches_r(r_multivariate_dataset: pd.DataFrame) -> None:
    reference = _load_benchmark("vecm")
    expected = reference["expected"]
    params = reference["params"]
    rtol = float(reference["rtol"])

    result = run_vecm(
        r_multivariate_dataset,
        params["time"],
        params["variables"],
        coint_rank=params["coint_rank"],
        k_ar_diff=params["k_ar_diff"],
    )

    for key, expected_value in expected["parameters"].items():
        assert key in result.estimates, f"vecm : paramètre {key} absent"
        _assert_close(result.estimates[key], expected_value, rtol, f"vecm {key}")

    metrics = result.model_metrics
    _assert_close(
        metrics["log_likelihood"],
        expected["log_likelihood"],
        rtol,
        "vecm log-vraisemblance",
    )
    np.testing.assert_allclose(
        [root["modulus"] for root in metrics["roots"]],
        expected["roots_modulus"],
        rtol=rtol,
        atol=1e-12,
    )

    actual_cov = metrics["residual_covariance"]
    for row_name, row in expected["residual_covariance_mle"].items():
        row_key = row_name.removesuffix(".d")
        for column_name, expected_value in row.items():
            column_key = column_name.removesuffix(".d")
            _assert_close(
                actual_cov[row_key][column_key],
                expected_value,
                rtol,
                f"vecm covariance {row_key}/{column_key}",
            )

    for variable, expected_lb in expected["ljung_box"].items():
        actual_lb = metrics["ljung_box"][variable]
        assert actual_lb["lags"] == expected_lb["lags"]
        assert actual_lb["model_df"] == expected_lb["model_df"]
        _assert_close(
            actual_lb["statistic"],
            expected_lb["statistic"],
            rtol,
            f"vecm Ljung-Box {variable} statistique",
        )
        _assert_close(
            actual_lb["p_value"],
            expected_lb["p_value"],
            rtol,
            f"vecm Ljung-Box {variable} p-value",
        )

    tables = metrics["tables"]
    for table_name, expected_key in (
        ("irf", "irf_non_orthogonalized"),
        ("irf_orthogonalized", "irf_orthogonalized"),
    ):
        actual_lookup = {
            (row["horizon"], row["impulse"], row["response"]): row["value"]
            for row in tables[table_name]
        }
        for impulse, responses in expected[expected_key].items():
            for response, expected_values in responses.items():
                actual_values = [
                    actual_lookup[(horizon, impulse, response)]
                    for horizon in range(len(expected_values))
                ]
                np.testing.assert_allclose(
                    actual_values,
                    expected_values,
                    rtol=rtol,
                    atol=1e-12,
                    err_msg=f"vecm {table_name} {impulse}->{response}",
                )

    assert "r_documentation" in reference
    assert reference["r_documentation"]["notes"]


def test_garch_matches_r(r_garch_dataset: pd.DataFrame) -> None:
    reference = _load_benchmark("garch")
    expected = reference["expected"]
    params = reference["params"]
    rtol = float(reference["rtol"])

    result = run_garch(
        r_garch_dataset,
        params["time"],
        params["value"],
        p=params["p"],
        q=params["q"],
        mean=params["mean"],
        dist=params["dist"],
    )

    for name, expected_value in expected["coefficients"].items():
        assert name in result.estimates, f"garch : coefficient {name} absent"
        _assert_close(
            result.estimates[name],
            expected_value,
            rtol,
            f"garch coefficient {name}",
        )

    _assert_close(
        result.model_metrics["log_likelihood"],
        expected["log_likelihood"],
        rtol,
        "garch log-vraisemblance",
    )
    _assert_close(
        result.model_metrics["aic"],
        expected["aic_total"],
        rtol,
        "garch AIC",
    )
    _assert_close(
        result.model_metrics["bic"],
        expected["bic_total"],
        rtol,
        "garch BIC",
    )
    _assert_close(
        result.model_metrics["persistence"],
        expected["persistence"],
        rtol,
        "garch persistance",
    )
    assert result.model_metrics["converged"] is True
    assert expected["convergence"] == 0

    # Erreurs standard / p-values : documentées dans le benchmark (covariance
    # robuste arch vs standard rugarch), non comparées numériquement.
    assert "standard_errors" in expected
    assert "p_values" in expected


def test_local_level_model_matches_r(r_statespace_dataset: pd.DataFrame) -> None:
    reference = _load_benchmark("local_level_model")
    expected = reference["expected"]
    params = reference["params"]
    rtol = float(reference["rtol"])

    result = run_local_level_model(r_statespace_dataset, params["time"], params["value"])

    for name, expected_value in expected["coefficients"].items():
        assert name in result.estimates, f"local_level_model : {name} absent"
        _assert_close(
            result.estimates[name],
            expected_value,
            rtol,
            f"local_level_model {name}",
        )

    # Log-vraisemblance R (StructTS) conservée à titre documentaire : conventions
    # d'initialisation/diffuse likelihood différentes de statsmodels.
    assert "loglik_r_structts" in expected
    assert math.isfinite(result.model_metrics["log_likelihood"])


def test_unobserved_components_matches_r(r_statespace_dataset: pd.DataFrame) -> None:
    reference = _load_benchmark("unobserved_components")
    expected = reference["expected"]
    params = reference["params"]
    rtol = float(reference["rtol"])

    result = run_unobserved_components(
        r_statespace_dataset,
        params["time"],
        params["value"],
        level=params["level"],
        trend=params["trend"],
        seasonal=params["seasonal"],
    )

    for name, expected_value in expected["coefficients"].items():
        assert name in result.estimates, f"unobserved_components : {name} absent"
        _assert_close(
            result.estimates[name],
            expected_value,
            rtol,
            f"unobserved_components {name}",
        )

    assert "loglik_r_structts" in expected
    assert math.isfinite(result.model_metrics["log_likelihood"])
