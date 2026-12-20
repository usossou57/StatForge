"""Tests unitaires T22.6 : espace d'état / filtre de Kalman."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from app.errors import InvalidMethodInputError
from app.results.codegen import generate_reproducible_code
from app.timeseries.statespace import (
    LOCAL_LEVEL_SPEC,
    UNOBSERVED_COMPONENTS_SPEC,
    run_local_level_model,
    run_unobserved_components,
)


def _make_local_level_df(n: int = 120, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    mu = np.zeros(n)
    for t in range(1, n):
        mu[t] = mu[t - 1] + rng.normal(0, 0.3)
    y = mu + rng.normal(0, 0.5, n)
    return pd.DataFrame(
        {"date": pd.date_range("2020-01-01", periods=n, freq="MS"), "value": y}
    )


def _make_uc_df(n: int = 144, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    level = 10.0 + 0.02 * np.cumsum(rng.normal(0, 0.2, n))
    seasonal = 1.5 * np.sin(2.0 * np.pi * t / 12.0)
    y = level + seasonal + rng.normal(0, 0.3, n)
    return pd.DataFrame(
        {"date": pd.date_range("2010-01-01", periods=n, freq="MS"), "value": y}
    )


@pytest.fixture(scope="module")
def ll_df() -> pd.DataFrame:
    return _make_local_level_df()


@pytest.fixture(scope="module")
def ll_result(ll_df: pd.DataFrame):
    return run_local_level_model(ll_df, "date", "value")


@pytest.fixture(scope="module")
def uc_df() -> pd.DataFrame:
    return _make_uc_df()


@pytest.fixture(scope="module")
def uc_result(uc_df: pd.DataFrame):
    return run_unobserved_components(
        uc_df, "date", "value", level="local level", trend=False, seasonal=12
    )


def test_specs() -> None:
    assert LOCAL_LEVEL_SPEC.method_id == "local_level_model"
    assert LOCAL_LEVEL_SPEC.r_reference == "stats::StructTS"
    assert UNOBSERVED_COMPONENTS_SPEC.method_id == "unobserved_components"
    assert UNOBSERVED_COMPONENTS_SPEC.phase == 22


def test_local_level_nominal(ll_df: pd.DataFrame, ll_result) -> None:
    result = ll_result
    assert result.method == "local_level_model"
    assert result.sample_size == len(ll_df)
    assert result.variables == {"date": {"role": "time"}, "value": {"role": "value"}}
    assert "sigma2.irregular" in result.estimates
    assert "sigma2.level" in result.estimates
    for name, value in result.estimates.items():
        assert math.isfinite(value)
        assert value >= 0.0
        if name in result.standard_errors:
            assert result.standard_errors[name] >= 0.0
    metrics = result.model_metrics
    assert metrics["model"] == "local_level_model"
    assert metrics["level"] == "local level"
    assert metrics["trend"] is False
    assert metrics["seasonal"] is None
    assert metrics["converged"] is True
    assert math.isfinite(metrics["log_likelihood"])
    assert math.isfinite(metrics["aic"])
    assert math.isfinite(metrics["bic"])
    assert metrics["n_obs_used"] == len(ll_df)
    assert metrics["frequency"] == "M"
    lb = metrics["ljung_box"]
    assert 0.0 <= lb["p_value"] <= 1.0
    assert lb["model_df"] == len(result.estimates)
    assert len(metrics["tables"]["fitted_values"]) == len(ll_df)
    assert any("Modèle d'espace d'état ajusté" in m for m in result.execution_log)


def test_unobserved_components_nominal(uc_df: pd.DataFrame, uc_result) -> None:
    result = uc_result
    assert result.method == "unobserved_components"
    assert result.sample_size == len(uc_df)
    assert "sigma2.irregular" in result.estimates
    assert "sigma2.level" in result.estimates
    assert "sigma2.seasonal" in result.estimates
    metrics = result.model_metrics
    assert metrics["level"] == "local level"
    assert metrics["seasonal"] == 12
    assert isinstance(metrics["converged"], bool)
    assert math.isfinite(metrics["log_likelihood"])
    assert len(metrics["tables"]["fitted_values"]) == len(uc_df)


def test_local_level_trims_missing(ll_df: pd.DataFrame) -> None:
    df = ll_df.copy()
    df.loc[0, "value"] = np.nan
    df.loc[len(df) - 1, "value"] = np.nan
    result = run_local_level_model(df, "date", "value")
    assert result.model_metrics["n_obs_dropped"] == 2
    assert result.sample_size == len(df) - 2


def test_local_level_rejects_internal_missing(ll_df: pd.DataFrame) -> None:
    df = ll_df.copy()
    df.loc[30, "value"] = np.nan
    with pytest.raises(InvalidMethodInputError, match="manquantes internes"):
        run_local_level_model(df, "date", "value")


def test_local_level_rejects_non_datetime(ll_df: pd.DataFrame) -> None:
    df = ll_df.copy()
    df["date"] = df["date"].astype(str)
    with pytest.raises(InvalidMethodInputError, match="datetime"):
        run_local_level_model(df, "date", "value")


def test_local_level_rejects_irregular_frequency(ll_df: pd.DataFrame) -> None:
    df = ll_df.copy()
    df.loc[len(df) - 1, "date"] = df.loc[len(df) - 1, "date"] + pd.DateOffset(months=2)
    with pytest.raises(InvalidMethodInputError, match="Fréquence"):
        run_local_level_model(df, "date", "value")


def test_local_level_rejects_constant(ll_df: pd.DataFrame) -> None:
    df = ll_df.copy()
    df["value"] = 1.0
    with pytest.raises(InvalidMethodInputError, match="constante"):
        run_local_level_model(df, "date", "value")


def test_local_level_rejects_too_few() -> None:
    df = _make_local_level_df(n=8)
    with pytest.raises(InvalidMethodInputError, match="Observations insuffisantes"):
        run_local_level_model(df, "date", "value")


def test_unobserved_components_rejects_invalid_level(uc_df: pd.DataFrame) -> None:
    with pytest.raises(InvalidMethodInputError, match="Niveau invalide"):
        run_unobserved_components(uc_df, "date", "value", level="nonsense")


def test_unobserved_components_rejects_invalid_trend(uc_df: pd.DataFrame) -> None:
    with pytest.raises(InvalidMethodInputError, match="trend"):
        run_unobserved_components(uc_df, "date", "value", trend="yes")  # type: ignore[arg-type]


@pytest.mark.parametrize("seasonal", [1, -1, 1.5, True, "12"])
def test_unobserved_components_rejects_invalid_seasonal(
    uc_df: pd.DataFrame, seasonal: object
) -> None:
    with pytest.raises(InvalidMethodInputError, match="seasonal"):
        run_unobserved_components(uc_df, "date", "value", seasonal=seasonal)  # type: ignore[arg-type]


def test_unobserved_components_rejects_short_seasonal(uc_df: pd.DataFrame) -> None:
    short = uc_df.head(20).copy()
    with pytest.raises(InvalidMethodInputError, match="saisonnière"):
        run_unobserved_components(short, "date", "value", seasonal=12)


def test_unobserved_components_rejects_missing_column(uc_df: pd.DataFrame) -> None:
    with pytest.raises(InvalidMethodInputError, match="Variables manquantes"):
        run_unobserved_components(uc_df, "date", "nope")


def test_local_level_generated_code_compiles(ll_result) -> None:
    code = ll_result.generated_code
    assert "UnobservedComponents" in code
    assert "Modèle d'espace d'état ajusté" in code
    compile(code, "<local_level>", "exec")


def test_unobserved_components_generated_code_compiles(uc_result) -> None:
    code = uc_result.generated_code
    assert "UnobservedComponents" in code
    compile(code, "<uc>", "exec")


def test_codegen_registry_statespace() -> None:
    code = generate_reproducible_code(
        "local_level_model",
        {"time": "date", "value": "value", "level": "local level", "trend": False, "seasonal": None, "method_name": "local_level_model"},
    )
    compile(code, "<ll_registry>", "exec")
    code2 = generate_reproducible_code(
        "unobserved_components",
        {"time": "date", "value": "value", "level": "local linear trend", "trend": False, "seasonal": 12, "method_name": "unobserved_components"},
    )
    compile(code2, "<uc_registry>", "exec")
