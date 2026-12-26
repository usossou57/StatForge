"""Intégration de la Phase 22 (T22.1, T22.2 et T22.3) : registre, outils et codegen."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.agent.tools import TOOL_SCHEMAS, execute_tool
from app.results.codegen import generate_reproducible_code, list_codegen_methods
from app.results.models import AnalysisResult
from app.statistics.registry import get_method, list_methods
from app.timeseries.arima import run_arima
from app.timeseries.decomposition import run_holt_winters, run_stl_decomposition
from app.timeseries.forecast import forecast_series, run_backtest
from app.timeseries.garch import run_garch
from app.timeseries.statespace import run_local_level_model, run_unobserved_components
from app.timeseries.stationarity import (
    run_adf_test,
    run_cointegration_test,
    run_granger_causality,
    run_kpss_test,
)
from app.timeseries.var import run_var, run_vecm

TIMESERIES_METHOD_IDS = {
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
    "forecast_series",
    "backtest",
    "backtest_series",
}
TIMESERIES_TOOL_NAMES = {
    "run_stl_decomposition",
    "run_holt_winters",
    "run_adf_test",
    "run_kpss_test",
    "run_cointegration_test",
    "run_granger_causality",
    "run_arima",
    "run_var",
    "run_vecm",
    "run_garch",
    "run_local_level_model",
    "run_unobserved_components",
    "run_forecast_series",
    "run_backtest",
}


def _make_series_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 48
    t = np.arange(n)
    index = pd.date_range("2020-01-01", periods=n, freq="MS")
    values = (
        20.0
        + 0.2 * t
        + 3.0 * np.sin(2.0 * np.pi * t / 12.0)
        + 1.5 * np.cos(2.0 * np.pi * t / 12.0)
        + rng.normal(0.0, 0.5, n)
    )
    return pd.DataFrame({"date": index, "value": values})


def _make_multivariate_df() -> pd.DataFrame:
    rng = np.random.default_rng(20241220)
    n = 120
    t = np.arange(n, dtype=float)
    index = pd.date_range("2010-01-01", periods=n, freq="MS")
    rw = np.cumsum(rng.normal(0.05, 1.0, n))
    x = np.cumsum(rng.normal(0.02, 1.0, n))
    noise = np.zeros(n)
    noise[1:] = 0.4 * rng.normal(size=n - 1)
    y = 2.0 * x + noise
    cause = np.zeros(n)
    effect = np.zeros(n)
    for position in range(1, n):
        cause[position] = 0.7 * cause[position - 1] + rng.normal()
        effect[position] = (
            0.5 * effect[position - 1] + 0.8 * cause[position - 1] + rng.normal()
        )
    return pd.DataFrame(
        {
            "date": index,
            "rw": rw,
            "x": x,
            "y": y,
            "cause": cause,
            "effect": effect,
            "stationary": np.sin(2.0 * np.pi * t / 12.0)
            + 0.2 * rng.normal(size=n),
        }
    )


@pytest.fixture(scope="module")
def ts_df() -> pd.DataFrame:
    return _make_series_df()


@pytest.fixture(scope="module")
def ts_multi_df() -> pd.DataFrame:
    return _make_multivariate_df()


def test_registry_lists_timeseries_methods() -> None:
    methods = {spec.method_id: spec for spec in list_methods(family="timeseries")}
    assert set(methods) == TIMESERIES_METHOD_IDS
    for method_id, spec in methods.items():
        assert spec.phase == 22
        assert spec.family == "timeseries"
        registered_spec, func = get_method(method_id)
        assert registered_spec == spec
        assert callable(func)
    assert methods["stl_decomposition"].r_reference == "stats::stl"
    assert "forecast::hw" in methods["holt_winters"].r_reference
    assert "stats::HoltWinters" in methods["holt_winters"].r_reference
    assert methods["adf_test"].r_reference == "tseries::adf.test"
    assert methods["kpss_test"].r_reference == "tseries::kpss.test"
    assert methods["cointegration_test"].r_reference == "urca::ca.jo"
    assert methods["granger_causality"].r_reference == "lmtest::grangertest"
    assert methods["arima"].r_reference == "forecast::Arima"
    assert methods["arima"].reference_impl == "statsmodels.tsa.arima.model.ARIMA"
    assert methods["var"].r_reference == "vars::VAR"
    assert (
        methods["var"].reference_impl
        == "statsmodels.tsa.vector_ar.var_model.VAR"
    )
    assert methods["vecm"].r_reference == "urca::ca.jo"
    assert methods["vecm"].reference_impl == "statsmodels.tsa.vector_ar.vecm.VECM"
    assert methods["garch"].r_reference == "rugarch::ugarchfit"
    assert methods["garch"].reference_impl == "arch.univariate.arch_model"
    assert methods["local_level_model"].r_reference == "stats::StructTS"
    assert (
        methods["unobserved_components"].reference_impl
        == "statsmodels.tsa.statespace.structural.UnobservedComponents"
    )


def test_codegen_registry_covers_timeseries_methods() -> None:
    registered = set(list_codegen_methods())
    assert TIMESERIES_METHOD_IDS <= registered

    params_by_method = {
        "stl_decomposition": {"time": "date", "value": "value", "period": 12},
        "holt_winters": {
            "time": "date",
            "value": "value",
            "seasonal_periods": 12,
            "trend": "add",
            "seasonal": "add",
        },
        "adf_test": {
            "time": "date",
            "value": "rw",
            "regression": "ct",
            "maxlag": 4,
            "autolag": None,
        },
        "kpss_test": {
            "time": "date",
            "value": "rw",
            "regression": "c",
            "nlags": 4,
        },
        "cointegration_test": {
            "time": "date",
            "variables": ["y", "x"],
            "method": "engle_granger",
            "trend": "c",
            "maxlag": 4,
            "autolag": None,
        },
        "granger_causality": {
            "time": "date",
            "cause": "cause",
            "effect": "effect",
            "max_lag": 2,
        },
        "arima": {
            "time": "date",
            "value": "value",
            "order": [1, 1, 1],
            "seasonal_order": None,
            "exog": None,
        },
        "var": {
            "time": "date",
            "variables": ["cause", "effect"],
            "max_lag": 2,
        },
        "vecm": {
            "time": "date",
            "variables": ["x", "y"],
            "coint_rank": 1,
            "k_ar_diff": 1,
        },
        "garch": {
            "time": "date",
            "value": "value",
            "p": 1,
            "q": 1,
            "mean": "Constant",
            "dist": "normal",
        },
        "local_level_model": {
            "time": "date",
            "value": "value",
        },
        "unobserved_components": {
            "time": "date",
            "value": "value",
            "level": "local level",
            "trend": False,
            "seasonal": None,
        },
        "forecast_series": {
            "time": "date",
            "value": "value",
            "model": "arima",
            "horizon": 3,
            "model_params": {"order": [1, 0, 0]},
        },
        "backtest_series": {
            "time": "date",
            "value": "value",
            "model": "arima",
            "initial_window": 24,
            "horizon": 3,
            "step": 3,
            "model_params": {"order": [1, 0, 0]},
        },
    }
    for method_id, params in params_by_method.items():
        code = generate_reproducible_code(method_id, params)
        assert isinstance(code, str) and code.strip()
        compile(code, f"<{method_id}>", "exec")

    johansen_code = generate_reproducible_code(
        "cointegration_test",
        {
            "time": "date",
            "variables": ["y", "x", "rw"],
            "method": "johansen",
            "trend": "c",
            "k_ar_diff": 1,
        },
    )
    compile(johansen_code, "<cointegration_test_johansen>", "exec")

    sarima_code = generate_reproducible_code(
        "arima",
        {
            "time": "date",
            "value": "value",
            "order": [1, 1, 0],
            "seasonal_order": [0, 1, 0, 12],
            "exog": None,
        },
    )
    compile(sarima_code, "<arima_sarima>", "exec")

    sarimax_code = generate_reproducible_code(
        "arima",
        {
            "time": "date",
            "value": "effect",
            "order": [1, 0, 0],
            "seasonal_order": None,
            "exog": ["cause"],
        },
    )
    compile(sarimax_code, "<arima_sarimax>", "exec")


def test_timeseries_tools_exposed_and_dispatched(
    ts_df: pd.DataFrame, ts_multi_df: pd.DataFrame
) -> None:
    tool_names = {schema["function"]["name"] for schema in TOOL_SCHEMAS}
    assert TIMESERIES_TOOL_NAMES <= tool_names

    stl_result = execute_tool(
        "run_stl_decomposition",
        {"time": "date", "value": "value", "period": 12},
        df=ts_df,
    )
    assert isinstance(stl_result, AnalysisResult)
    assert stl_result.method == "stl_decomposition"

    hw_result = execute_tool(
        "run_holt_winters",
        {
            "time": "date",
            "value": "value",
            "seasonal_periods": 12,
            "trend": "add",
            "seasonal": "add",
        },
        df=ts_df,
    )
    assert isinstance(hw_result, AnalysisResult)
    assert hw_result.method == "holt_winters"

    adf_result = execute_tool(
        "run_adf_test",
        {"time": "date", "value": "rw", "regression": "ct", "maxlag": 4, "autolag": None},
        df=ts_multi_df,
    )
    assert isinstance(adf_result, AnalysisResult)
    assert adf_result.method == "adf_test"

    kpss_result = execute_tool(
        "run_kpss_test",
        {"time": "date", "value": "rw", "regression": "c", "nlags": 4},
        df=ts_multi_df,
    )
    assert isinstance(kpss_result, AnalysisResult)
    assert kpss_result.method == "kpss_test"

    coint_result = execute_tool(
        "run_cointegration_test",
        {
            "time": "date",
            "variables": ["y", "x"],
            "method": "engle_granger",
            "trend": "c",
            "maxlag": 4,
            "autolag": None,
        },
        df=ts_multi_df,
    )
    assert isinstance(coint_result, AnalysisResult)
    assert coint_result.method == "cointegration_test"

    granger_result = execute_tool(
        "run_granger_causality",
        {"time": "date", "cause": "cause", "effect": "effect", "max_lag": 2},
        df=ts_multi_df,
    )
    assert isinstance(granger_result, AnalysisResult)
    assert granger_result.method == "granger_causality"

    arima_result = execute_tool(
        "run_arima",
        {
            "time": "date",
            "value": "value",
            "order": [1, 1, 0],
            "seasonal_order": None,
            "exog": None,
        },
        df=ts_df,
    )
    assert isinstance(arima_result, AnalysisResult)
    assert arima_result.method == "arima"
    assert arima_result.model_metrics["order"] == [1, 1, 0]

    sarimax_result = execute_tool(
        "run_arima",
        {
            "time": "date",
            "value": "effect",
            "order": [1, 0, 0],
            "exog": ["cause"],
        },
        df=ts_multi_df,
    )
    assert isinstance(sarimax_result, AnalysisResult)
    assert sarimax_result.model_metrics["exog"] == ["cause"]

    var_result = execute_tool(
        "run_var",
        {"time": "date", "variables": ["cause", "effect"], "max_lag": 2},
        df=ts_multi_df,
    )
    assert isinstance(var_result, AnalysisResult)
    assert var_result.method == "var"
    assert var_result.model_metrics["max_lag"] == 2

    vecm_result = execute_tool(
        "run_vecm",
        {
            "time": "date",
            "variables": ["x", "y"],
            "coint_rank": 1,
            "k_ar_diff": 1,
        },
        df=ts_multi_df,
    )
    assert isinstance(vecm_result, AnalysisResult)
    assert vecm_result.method == "vecm"
    assert vecm_result.model_metrics["coint_rank"] == 1

    garch_result = execute_tool(
        "run_garch",
        {"time": "date", "value": "value", "p": 1, "q": 1},
        df=ts_df,
    )
    assert isinstance(garch_result, AnalysisResult)
    assert garch_result.method == "garch"
    assert garch_result.model_metrics["p"] == 1

    ll_result = execute_tool(
        "run_local_level_model",
        {"time": "date", "value": "value"},
        df=ts_df,
    )
    assert isinstance(ll_result, AnalysisResult)
    assert ll_result.method == "local_level_model"

    uc_result = execute_tool(
        "run_unobserved_components",
        {"time": "date", "value": "value", "level": "local level", "trend": False, "seasonal": None},
        df=ts_df,
    )
    assert isinstance(uc_result, AnalysisResult)
    assert uc_result.method == "unobserved_components"

    fc_result = execute_tool(
        "run_forecast_series",
        {"time": "date", "value": "value", "model": "local_level_model", "horizon": 3},
        df=ts_df,
    )
    assert isinstance(fc_result, AnalysisResult)
    assert fc_result.method == "forecast_series"

    bt_result = execute_tool(
        "run_backtest",
        {"time": "date", "value": "value", "model": "local_level_model", "initial_window": 24, "horizon": 2, "step": 2},
        df=ts_df,
    )
    assert isinstance(bt_result, AnalysisResult)
    assert bt_result.method == "backtest_series"

    with pytest.raises(ValueError, match="DataFrame"):
        execute_tool(
            "run_stl_decomposition",
            {"time": "date", "value": "value", "period": 12},
            df=None,
        )
    with pytest.raises(ValueError, match="DataFrame"):
        execute_tool(
            "run_holt_winters",
            {
                "time": "date",
                "value": "value",
                "seasonal_periods": 12,
                "trend": "add",
                "seasonal": "add",
            },
            df=None,
        )
    for tool_name, arguments in [
        ("run_adf_test", {"time": "date", "value": "rw"}),
        ("run_kpss_test", {"time": "date", "value": "rw"}),
        (
            "run_cointegration_test",
            {"time": "date", "variables": ["y", "x"]},
        ),
        (
            "run_granger_causality",
            {"time": "date", "cause": "cause", "effect": "effect", "max_lag": 1},
        ),
        ("run_arima", {"time": "date", "value": "value", "order": [1, 0, 0]}),
        (
            "run_var",
            {"time": "date", "variables": ["cause", "effect"], "max_lag": 1},
        ),
        (
            "run_vecm",
            {
                "time": "date",
                "variables": ["x", "y"],
                "coint_rank": 1,
                "k_ar_diff": 1,
            },
        ),
        ("run_garch", {"time": "date", "value": "value", "p": 1, "q": 1}),
        ("run_local_level_model", {"time": "date", "value": "value"}),
        ("run_unobserved_components", {"time": "date", "value": "value"}),
        ("run_forecast_series", {"time": "date", "value": "value"}),
        ("run_backtest", {"time": "date", "value": "value", "model": "local_level_model", "initial_window": 24, "horizon": 2, "step": 2}),
    ]:
        with pytest.raises(ValueError, match="DataFrame"):
            execute_tool(tool_name, arguments, df=None)


@pytest.mark.parametrize(
    "case_id",
    [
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
        "forecast_series",
        "backtest_series",
    ],
)
def test_generated_timeseries_code_runs_standalone(
    ts_df: pd.DataFrame,
    ts_multi_df: pd.DataFrame,
    case_id: str,
) -> None:
    if case_id == "stl_decomposition":
        result = run_stl_decomposition(ts_df, "date", "value", 12)
        source_df = ts_df
        expected_token = "trend"
    elif case_id == "holt_winters":
        result = run_holt_winters(ts_df, "date", "value", 12, "add", "add")
        source_df = ts_df
        expected_token = "trend"
    elif case_id == "adf_test":
        result = run_adf_test(ts_multi_df, "date", "rw", regression="ct", maxlag=4, autolag=None)
        source_df = ts_multi_df
        expected_token = "ADF"
    elif case_id == "kpss_test":
        result = run_kpss_test(ts_multi_df, "date", "rw", regression="c", nlags=4)
        source_df = ts_multi_df
        expected_token = "KPSS"
    elif case_id == "cointegration_test":
        result = run_cointegration_test(
            ts_multi_df,
            "date",
            ["y", "x"],
            method="engle_granger",
            trend="c",
            maxlag=4,
            autolag=None,
        )
        source_df = ts_multi_df
        expected_token = "Engle-Granger"
    elif case_id == "granger_causality":
        result = run_granger_causality(
            ts_multi_df, "date", "cause", "effect", max_lag=2
        )
        source_df = ts_multi_df
        expected_token = "Lag 1"
    elif case_id == "var":
        result = run_var(ts_multi_df, "date", ["cause", "effect"], max_lag=2)
        source_df = ts_multi_df
        expected_token = "Modèle VAR ajusté"
    elif case_id == "vecm":
        result = run_vecm(
            ts_multi_df, "date", ["x", "y"], coint_rank=1, k_ar_diff=1
        )
        source_df = ts_multi_df
        expected_token = "Modèle VECM ajusté"
    elif case_id == "garch":
        result = run_garch(ts_df, "date", "value", p=1, q=1)
        source_df = ts_df
        expected_token = "Modèle GARCH ajusté"
    elif case_id == "local_level_model":
        result = run_local_level_model(ts_df, "date", "value")
        source_df = ts_df
        expected_token = "Modèle d'espace d'état ajusté"
    elif case_id == "unobserved_components":
        result = run_unobserved_components(ts_df, "date", "value", level="local level", trend=False, seasonal=None)
        source_df = ts_df
        expected_token = "Modèle d'espace d'état ajusté"
    elif case_id == "forecast_series":
        result = forecast_series({"df": ts_df, "time": "date", "value": "value", "model": "local_level_model"}, horizon=3)
        source_df = ts_df
        expected_token = "Prévision générée"
    elif case_id == "backtest_series":
        result = run_backtest(ts_df, "date", "value", model="local_level_model", initial_window=24, horizon=2, step=2)
        source_df = ts_df
        expected_token = "Backtesting"
    else:
        result = run_arima(ts_df, "date", "value", order=(1, 1, 0))
        source_df = ts_df
        expected_token = "Modèle ARIMA ajusté"

    code = result.generated_code
    assert code.strip()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        source_df.to_csv(tmp / "donnees.csv", index=False)
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=tmp,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    assert completed.returncode == 0, (
        f"Le script généré pour {case_id} a échoué :\n"
        f"stdout: {completed.stdout[-2000:]}\n"
        f"stderr: {completed.stderr[-2000:]}"
    )
    assert expected_token in completed.stdout


def test_generated_sarimax_code_runs_standalone(
    ts_multi_df: pd.DataFrame,
) -> None:
    result = run_arima(
        ts_multi_df,
        "date",
        "effect",
        order=(1, 0, 0),
        exog=["cause"],
    )
    code = result.generated_code
    assert code.strip()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        ts_multi_df.to_csv(tmp / "donnees.csv", index=False)
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=tmp,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    assert completed.returncode == 0, (
        f"Le script SARIMAX généré a échoué :\n"
        f"stdout: {completed.stdout[-2000:]}\n"
        f"stderr: {completed.stderr[-2000:]}"
    )
    assert "Modèle ARIMA ajusté" in completed.stdout
    assert "Ljung-Box" in completed.stdout
