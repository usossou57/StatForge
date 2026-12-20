"""Tests unitaires T22.1 : décomposition STL et Holt-Winters."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest

from app.errors import InvalidMethodInputError
from app.results.models import AnalysisResult
from app.timeseries.decomposition import (
    run_holt_winters,
    run_stl_decomposition,
)
from app.timeseries.validation import normalize_frequency, validate_timeseries_inputs


def _make_series(n: int = 48, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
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


@pytest.fixture
def ts_df() -> pd.DataFrame:
    return _make_series()


# ============================================================================
# Validation de la convention temporelle
# ============================================================================


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("D", "D"),
        ("W-SUN", "W"),
        ("ME", "M"),
        ("MS", "M"),
        ("QE-DEC", "Q"),
        ("QS-JAN", "Q"),
        ("YE-DEC", "Y"),
        ("YS-JAN", "Y"),
        ("A", "Y"),
    ],
)
def test_normalize_frequency(raw: str, expected: str) -> None:
    assert normalize_frequency(raw) == expected


@pytest.mark.parametrize("raw", ["h", "min", "S", "B", "inconnue"])
def test_normalize_frequency_rejects_unsupported(raw: str) -> None:
    with pytest.raises(InvalidMethodInputError, match="non supportée"):
        normalize_frequency(raw)


@pytest.mark.parametrize(
    ("freq", "expected_freq", "periods"),
    [
        ("D", "D", 20),
        ("W", "W", 16),
        ("MS", "M", 24),
        ("QE", "Q", 12),
        ("YS", "Y", 8),
    ],
)
def test_validate_timeseries_accepts_supported_regular_frequencies(
    freq: str, expected_freq: str, periods: int
) -> None:
    index = pd.date_range("2020-01-01", periods=periods, freq=freq)
    df = pd.DataFrame({"date": index, "value": np.arange(periods, dtype=float)})
    validated = validate_timeseries_inputs(df, "date", "value")
    assert validated.frequency == expected_freq
    assert len(validated.series) == periods
    assert validated.series.index.freq is not None


def test_validate_timeseries_errors() -> None:
    df = _make_series()

    with pytest.raises(InvalidMethodInputError, match="Variables manquantes"):
        validate_timeseries_inputs(df, "absent", "value")
    with pytest.raises(InvalidMethodInputError, match="Variables manquantes"):
        validate_timeseries_inputs(df, "date", "absent")

    df_text_date = df.assign(date=df["date"].astype(str))
    with pytest.raises(InvalidMethodInputError, match="datetime"):
        validate_timeseries_inputs(df_text_date, "date", "value")

    df_text_value = df.assign(value=df["value"].astype(str))
    with pytest.raises(InvalidMethodInputError, match="numérique"):
        validate_timeseries_inputs(df_text_value, "date", "value")

    df_bool_value = df.assign(value=True)
    with pytest.raises(InvalidMethodInputError, match="numérique"):
        validate_timeseries_inputs(df_bool_value, "date", "value")

    df_dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(InvalidMethodInputError, match="double"):
        validate_timeseries_inputs(df_dup, "date", "value")

    df_irregular = df.drop(index=3).reset_index(drop=True)
    with pytest.raises(InvalidMethodInputError, match="Fréquence"):
        validate_timeseries_inputs(df_irregular, "date", "value")

    df_hourly = df.copy()
    df_hourly["date"] = pd.date_range("2020-01-01", periods=len(df_hourly), freq="h")
    with pytest.raises(InvalidMethodInputError, match="non supportée"):
        validate_timeseries_inputs(df_hourly, "date", "value")

    df_inf = df.copy()
    df_inf.loc[0, "value"] = np.inf
    with pytest.raises(InvalidMethodInputError, match="non finies"):
        validate_timeseries_inputs(df_inf, "date", "value")

    df_empty = pd.DataFrame(
        {"date": pd.Series(dtype="datetime64[ns]"), "value": pd.Series(dtype=float)}
    )
    with pytest.raises(InvalidMethodInputError, match="Aucune observation"):
        validate_timeseries_inputs(df_empty, "date", "value")


def test_validate_timeseries_drops_edge_missing_and_sorts() -> None:
    df = _make_series(24)
    df.loc[0, "value"] = np.nan
    df.loc[23, "value"] = np.nan
    shuffled = df.sample(frac=1.0, random_state=3).reset_index(drop=True)
    validated = validate_timeseries_inputs(shuffled, "date", "value")
    assert len(validated.series) == 22
    assert validated.n_obs_dropped == 2
    assert validated.series.index.is_monotonic_increasing
    assert any("manquantes" in message for message in validated.preprocessing)
    assert any("Tri chronologique" in message for message in validated.preprocessing)


def test_validate_timeseries_rejects_internal_missing_value() -> None:
    df = _make_series(24)
    df.loc[5, "value"] = np.nan
    with pytest.raises(InvalidMethodInputError, match="manquantes internes"):
        validate_timeseries_inputs(df, "date", "value")


def test_validate_timeseries_rejects_missing_timestamp() -> None:
    df = _make_series(24)
    df.loc[4, "date"] = pd.NaT
    with pytest.raises(InvalidMethodInputError, match="dates manquantes"):
        validate_timeseries_inputs(df, "date", "value")


# ============================================================================
# T22.1 — Décomposition STL
# ============================================================================


def test_stl_nominal(ts_df: pd.DataFrame) -> None:
    result = run_stl_decomposition(ts_df, "date", "value", 12)
    assert isinstance(result, AnalysisResult)
    assert result.method == "stl_decomposition"
    assert result.sample_size == 48
    assert result.model_metrics["frequency"] == "M"
    assert result.model_metrics["period"] == 12
    assert result.model_metrics["n_obs_dropped"] == 0
    assert result.model_metrics["n_obs_used"] == 48
    assert result.variables == {
        "date": {"role": "time"},
        "value": {"role": "value"},
    }
    rows = result.model_metrics["tables"]["decomposition"]
    assert len(rows) == 48
    assert set(rows[0]) == {
        "time",
        "observed",
        "trend",
        "seasonal",
        "residual",
        "weight",
    }
    first = rows[0]
    assert math.isclose(
        first["observed"],
        first["trend"] + first["seasonal"] + first["residual"],
        rel_tol=1e-9,
        abs_tol=1e-9,
    )
    assert result.assumptions_checked == [
        "Série indexée par une colonne datetime régulière",
        "Fréquence constante déclarée (D, W, M, Q ou Y)",
        "Saisonnalité de période entière connue",
    ]
    assert result.execution_log
    assert "STL" in result.generated_code
    compile(result.generated_code, "<stl>", "exec")


def test_stl_rejects_invalid_period(ts_df: pd.DataFrame) -> None:
    for bad_period in (1, 0, -3, 2.5, True):
        with pytest.raises(InvalidMethodInputError, match="period"):
            run_stl_decomposition(ts_df, "date", "value", bad_period)  # type: ignore[arg-type]


def test_stl_rejects_short_series() -> None:
    index = pd.date_range("2020-01-01", periods=20, freq="MS")
    df = pd.DataFrame({"date": index, "value": np.arange(20, dtype=float)})
    with pytest.raises(InvalidMethodInputError, match="trop courte"):
        run_stl_decomposition(df, "date", "value", 12)


def test_stl_rejects_irregular_series() -> None:
    df = _make_series(48).drop(index=4).reset_index(drop=True)
    with pytest.raises(InvalidMethodInputError, match="Fréquence"):
        run_stl_decomposition(df, "date", "value", 12)


def test_stl_handles_edge_missing_value(ts_df: pd.DataFrame) -> None:
    df = ts_df.copy()
    df.loc[0, "value"] = np.nan
    df.loc[47, "value"] = np.nan
    result = run_stl_decomposition(df, "date", "value", 12)
    assert result.sample_size == 46
    assert result.model_metrics["n_obs_dropped"] == 2
    assert len(result.model_metrics["tables"]["decomposition"]) == 46


def test_stl_rejects_internal_missing_value(ts_df: pd.DataFrame) -> None:
    df = ts_df.copy()
    df.loc[3, "value"] = np.nan
    with pytest.raises(InvalidMethodInputError, match="manquantes internes"):
        run_stl_decomposition(df, "date", "value", 12)


# ============================================================================
# T22.1 — Holt-Winters
# ============================================================================


def test_holt_winters_nominal(ts_df: pd.DataFrame) -> None:
    result = run_holt_winters(ts_df, "date", "value", 12, "add", "add")
    assert isinstance(result, AnalysisResult)
    assert result.method == "holt_winters"
    assert result.sample_size == 48
    assert result.model_metrics["frequency"] == "M"
    assert result.model_metrics["trend"] == "add"
    assert result.model_metrics["seasonal"] == "add"
    assert result.model_metrics["seasonal_periods"] == 12
    assert result.model_metrics["sse"] >= 0.0
    assert math.isfinite(result.model_metrics["aic"])
    assert math.isfinite(result.model_metrics["aicc"])
    assert math.isfinite(result.model_metrics["bic"])
    assert set(result.estimates) == {"alpha", "beta", "gamma"}
    for value in result.estimates.values():
        assert 0.0 <= value <= 1.0
    assert not [d for d in result.diagnostics if d.code == "NONCONVERGENCE"]
    rows = result.model_metrics["tables"]["fitted_values"]
    assert len(rows) == 48
    assert {
        "time",
        "observed",
        "fitted",
        "residual",
        "level",
        "trend",
        "seasonal",
    } <= set(rows[0])
    assert math.isclose(
        rows[0]["observed"] - rows[0]["fitted"],
        rows[0]["residual"],
        rel_tol=1e-9,
        abs_tol=1e-9,
    )
    assert "Holt-Winters" in result.execution_log[-1]
    assert "ExponentialSmoothing" in result.generated_code
    compile(result.generated_code, "<holt_winters>", "exec")


def test_holt_winters_multiplicative_and_aliases(ts_df: pd.DataFrame) -> None:
    result = run_holt_winters(ts_df, "date", "value", 12, "multiplicative", "mul")
    assert result.model_metrics["trend"] == "mul"
    assert result.model_metrics["seasonal"] == "mul"
    rows = result.model_metrics["tables"]["fitted_values"]
    assert len(rows) == 48


def test_holt_winters_without_seasonal(ts_df: pd.DataFrame) -> None:
    result = run_holt_winters(ts_df, "date", "value", None, "add", None)
    assert result.model_metrics["seasonal_periods"] is None
    assert result.model_metrics["seasonal"] is None
    rows = result.model_metrics["tables"]["fitted_values"]
    assert "seasonal" not in rows[0]
    assert "level" in rows[0]
    assert "trend" in rows[0]


def test_holt_winters_parameter_validation(ts_df: pd.DataFrame) -> None:
    with pytest.raises(InvalidMethodInputError, match="seasonal_periods"):
        run_holt_winters(ts_df, "date", "value", None, "add", "add")
    with pytest.raises(InvalidMethodInputError, match="seasonal_periods"):
        run_holt_winters(ts_df, "date", "value", 1, "add", "add")
    with pytest.raises(InvalidMethodInputError, match="trend"):
        run_holt_winters(ts_df, "date", "value", 12, "quadratique", "add")
    with pytest.raises(InvalidMethodInputError, match="seasonal"):
        run_holt_winters(ts_df, "date", "value", 12, "add", "fourier")


def test_holt_winters_rejects_short_series() -> None:
    index = pd.date_range("2020-01-01", periods=20, freq="MS")
    df = pd.DataFrame({"date": index, "value": np.arange(20, dtype=float) + 5.0})
    with pytest.raises(InvalidMethodInputError, match="trop courte"):
        run_holt_winters(df, "date", "value", 12, "add", "add")


def test_holt_winters_rejects_nonpositive_for_multiplicative(
    ts_df: pd.DataFrame,
) -> None:
    df = ts_df.copy()
    df.loc[2, "value"] = 0.0
    with pytest.raises(InvalidMethodInputError, match="strictement positive"):
        run_holt_winters(df, "date", "value", 12, "add", "mul")
    with pytest.raises(InvalidMethodInputError, match="strictement positive"):
        run_holt_winters(df, "date", "value", 12, "mul", None)


def test_holt_winters_no_convergence_warning_for_regular_series(
    ts_df: pd.DataFrame,
) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = run_holt_winters(ts_df, "date", "value", 12, "add", "add")
    assert result.sample_size == 48
    convergence_warnings = [
        warning for warning in caught if "converge" in str(warning.message).lower()
    ]
    assert convergence_warnings == []
