"""Tests unitaires T22.3 : modèles ARIMA, SARIMA et SARIMAX."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from app.diagnostics.models import Severity
from app.errors import InvalidMethodInputError
from app.results.codegen import generate_reproducible_code
from app.timeseries.arima import ARIMA_SPEC, run_arima


def _make_ar1_df(n: int = 120, seed: int = 7) -> pd.DataFrame:
    """Série AR(1) déterministe : y_t = 10 + 0.8 (y_{t-1} - 10) + eps_t."""
    rng = np.random.default_rng(seed)
    eps = rng.normal(0.0, 1.0, n)
    values = np.zeros(n)
    values[0] = 10.0 + eps[0]
    for position in range(1, n):
        values[position] = (
            10.0 + 0.8 * (values[position - 1] - 10.0) + eps[position]
        )
    return pd.DataFrame(
        {
            "date": pd.date_range("2010-01-01", periods=n, freq="MS"),
            "y": values,
        }
    )


def _make_white_noise_df(n: int = 120, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "date": pd.date_range("2010-01-01", periods=n, freq="MS"),
            "y": rng.normal(20.0, 2.0, n),
        }
    )


def _make_seasonal_df(n: int = 120, seed: int = 2024) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    values = (
        30.0
        + 8.0 * np.sin(2.0 * np.pi * t / 12.0)
        + 0.2 * t
        + rng.normal(0.0, 1.0, n)
    )
    return pd.DataFrame(
        {
            "date": pd.date_range("2010-01-01", periods=n, freq="MS"),
            "y": values,
        }
    )


def _make_exog_df(n: int = 100, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    x = np.sin(2.0 * np.pi * t / 12.0) + 0.01 * t
    x2 = np.cos(t / 5.0)
    y = (
        5.0
        + 2.0 * x
        + 0.4 * np.roll(np.sin(t * 0.7), 1)
        + rng.normal(0.0, 0.5, n)
    )
    return pd.DataFrame(
        {
            "date": pd.date_range("2015-01-01", periods=n, freq="MS"),
            "y": y,
            "x": x,
            "x2": x2,
        }
    )


@pytest.fixture(scope="module")
def ar1_df() -> pd.DataFrame:
    return _make_ar1_df()


@pytest.fixture(scope="module")
def seasonal_df() -> pd.DataFrame:
    return _make_seasonal_df()


@pytest.fixture(scope="module")
def exog_df() -> pd.DataFrame:
    return _make_exog_df()


# ============================================================================
# Ajustement nominal
# ============================================================================


def test_arima_fixed_order_returns_coefficients(ar1_df: pd.DataFrame) -> None:
    result = run_arima(ar1_df, "date", "y", order=(1, 0, 0))
    assert result.method == "arima"
    assert result.method == ARIMA_SPEC.method_id
    assert result.sample_size == len(ar1_df)
    assert "const" in result.estimates
    assert "ar.L1" in result.estimates
    assert "sigma2" in result.estimates
    assert result.estimates["const"] == pytest.approx(10.0, abs=1.0)
    assert result.estimates["ar.L1"] == pytest.approx(0.8, abs=0.15)
    for key, value in result.estimates.items():
        assert isinstance(value, float)
        assert math.isfinite(value)
        assert key in result.standard_errors
        assert key in result.p_values
        assert key in result.confidence_intervals
        lower, upper = result.confidence_intervals[key]
        assert lower < value < upper
        assert 0.0 <= result.p_values[key] <= 1.0
    assert result.p_values["ar.L1"] < 0.05
    metrics = result.model_metrics
    assert metrics["method_family"] == "timeseries"
    assert metrics["order"] == [1, 0, 0]
    assert metrics["seasonal_order"] is None
    assert metrics["trend"] == "c"
    assert metrics["exog"] == []
    assert metrics["order_origin"] == "explicite"
    assert metrics["n_obs_used"] == len(ar1_df)
    assert metrics["n_obs_dropped"] == 0
    assert metrics["frequency"] == "M"
    assert metrics["raw_frequency"] == "MS"
    assert math.isfinite(metrics["aic"])
    assert math.isfinite(metrics["aicc"])
    assert math.isfinite(metrics["bic"])
    assert math.isfinite(metrics["log_likelihood"])
    assert metrics["tables"] == {}
    assert set(metrics["ljung_box"]) == {
        "statistic",
        "p_value",
        "lags",
        "model_df",
        "alpha",
    }
    assert metrics["ljung_box"]["lags"] == 10
    assert metrics["ljung_box"]["model_df"] == 1
    assert result.diagnostics == []
    assert result.warnings == []
    assert result.assumptions_checked == list(ARIMA_SPEC.assumptions)
    assert set(result.software_versions) >= {"statsmodels", "pandas", "numpy"}
    assert any("validée" in line for line in result.execution_log)
    assert any("Modèle ARIMA ajusté" in line for line in result.execution_log)
    assert any("Ljung-Box" in line for line in result.execution_log)
    assert "ARIMA" in result.generated_code
    compile(result.generated_code, "<arima>", "exec")


def test_arima_integrated_uses_no_constant(ar1_df: pd.DataFrame) -> None:
    result = run_arima(ar1_df, "date", "y", order=(1, 1, 0))
    assert result.model_metrics["trend"] == "n"
    assert result.model_metrics["order"] == [1, 1, 0]
    assert "const" not in result.estimates
    assert "ar.L1" in result.estimates
    assert result.model_metrics["ljung_box"]["model_df"] == 1


def test_arima_zero_seasonal_order_is_normalized(ar1_df: pd.DataFrame) -> None:
    result = run_arima(
        ar1_df, "date", "y", order=(1, 0, 0), seasonal_order=(0, 0, 0, 0)
    )
    assert result.model_metrics["seasonal_order"] is None


def test_arima_variables_metadata(ar1_df: pd.DataFrame) -> None:
    result = run_arima(ar1_df, "date", "y", order=(1, 0, 0))
    assert result.variables == {
        "date": {"role": "time"},
        "y": {"role": "value"},
    }


# ============================================================================
# Diagnostics des résidus et convergence
# ============================================================================


def test_arima_misspecified_order_triggers_autocorrelated_residuals(
    ar1_df: pd.DataFrame,
) -> None:
    result = run_arima(ar1_df, "date", "y", order=(0, 0, 0))
    codes = [finding.code for finding in result.diagnostics]
    assert "AUTOCORRELATED_RESIDUALS" in codes
    finding = next(
        item
        for item in result.diagnostics
        if item.code == "AUTOCORRELATED_RESIDUALS"
    )
    assert finding.severity == Severity.PROBABLE_ISSUE
    assert finding.details["test"] == "ljung_box"
    assert finding.details["lags"] == 10
    assert finding.details["model_df"] == 0
    assert finding.details["alpha"] == 0.05
    assert finding.details["variable"] == "y"
    assert finding.details["p_value"] < 0.05
    assert finding.details["p_value"] == pytest.approx(
        result.model_metrics["ljung_box"]["p_value"]
    )
    assert "Ljung-Box" in finding.message


def test_arima_correct_order_no_autocorrelation_diagnostic(
    ar1_df: pd.DataFrame,
) -> None:
    result = run_arima(ar1_df, "date", "y", order=(1, 0, 0))
    assert result.model_metrics["ljung_box"]["p_value"] >= 0.05
    assert result.diagnostics == []


def test_arima_white_noise_no_residual_diagnostic() -> None:
    df = _make_white_noise_df()
    result = run_arima(df, "date", "y", order=(1, 0, 0))
    assert result.model_metrics["ljung_box"]["p_value"] >= 0.05
    assert result.diagnostics == []


def test_arima_diagnostic_consistency_with_ljung_box(
    seasonal_df: pd.DataFrame,
) -> None:
    result = run_arima(
        seasonal_df,
        "date",
        "y",
        order=(1, 1, 0),
        seasonal_order=(0, 1, 0, 12),
    )
    p_value = result.model_metrics["ljung_box"]["p_value"]
    has_auto = any(
        finding.code == "AUTOCORRELATED_RESIDUALS"
        for finding in result.diagnostics
    )
    assert has_auto == (p_value < 0.05)


def test_arima_ljung_box_lags_follow_bounded_rule(
    seasonal_df: pd.DataFrame,
) -> None:
    result = run_arima(
        seasonal_df,
        "date",
        "y",
        order=(1, 1, 0),
        seasonal_order=(0, 1, 0, 12),
    )
    ljung_box = result.model_metrics["ljung_box"]
    assert ljung_box["lags"] == min(10, len(seasonal_df) // 5)
    assert ljung_box["model_df"] == 1


# ============================================================================
# SARIMA et SARIMAX
# ============================================================================


def test_arima_seasonal_order(seasonal_df: pd.DataFrame) -> None:
    result = run_arima(
        seasonal_df,
        "date",
        "y",
        order=(1, 1, 0),
        seasonal_order=(0, 1, 0, 12),
    )
    metrics = result.model_metrics
    assert metrics["order"] == [1, 1, 0]
    assert metrics["seasonal_order"] == [0, 1, 0, 12]
    assert metrics["trend"] == "n"
    assert "ar.L1" in result.estimates
    assert "sigma2" in result.estimates
    assert math.isfinite(metrics["aic"])
    assert result.generated_code.strip()
    assert "seasonal_order=(0, 1, 0, 12)" in result.generated_code
    compile(result.generated_code, "<sarima>", "exec")


def test_arima_sarimax_exog(exog_df: pd.DataFrame) -> None:
    result = run_arima(
        exog_df,
        "date",
        "y",
        order=(1, 0, 0),
        exog=["x", "x2"],
    )
    metrics = result.model_metrics
    assert metrics["exog"] == ["x", "x2"]
    assert metrics["trend"] == "c"
    assert "x" in result.estimates
    assert "x2" in result.estimates
    assert result.estimates["x"] == pytest.approx(2.0, abs=0.3)
    assert result.variables["x"] == {"role": "exog"}
    assert result.variables["x2"] == {"role": "exog"}
    assert result.variables["y"] == {"role": "value"}
    assert "x2" in result.generated_code
    assert "exog" in result.generated_code
    compile(result.generated_code, "<sarimax>", "exec")


# ============================================================================
# Recherche d'ordre par AIC
# ============================================================================


def test_arima_order_search_by_aic_is_logged_and_bounded() -> None:
    demo = pd.read_csv("tests/benchmarks/data/timeseries_demo.csv")
    demo["date"] = pd.to_datetime(demo["date"])

    result = run_arima(demo, "date", "value", order=None)
    metrics = result.model_metrics
    assert metrics["order_origin"] == "recherche_aic"
    selection = metrics["order_selection"]
    assert selection["criterion"] == "aic"
    assert selection["bounds"] == {
        "p": [0, 3],
        "d": [0, 2],
        "q": [0, 3],
    }
    assert selection["n_candidates"] == 48
    assert selection["selected_order"] == metrics["order"]
    assert selection["selected_aic"] == pytest.approx(metrics["aic"])

    grid_rows = metrics["tables"]["aic_grid_search"]
    assert len(grid_rows) == 48
    assert {(row["p"], row["d"], row["q"]) for row in grid_rows} == {
        (p, d, q)
        for p in range(4)
        for d in range(3)
        for q in range(4)
    }
    selected_rows = [row for row in grid_rows if row["selected"]]
    assert len(selected_rows) == 1
    selected = selected_rows[0]
    assert selected["status"] == "ok"
    assert [selected["p"], selected["d"], selected["q"]] == metrics["order"]
    assert selected["aic"] == pytest.approx(metrics["aic"])
    ok_aics = [
        row["aic"]
        for row in grid_rows
        if row["status"] == "ok" and row["aic"] is not None
    ]
    assert min(ok_aics) == pytest.approx(metrics["aic"])

    log = result.execution_log
    assert any("grille bornée" in line for line in log)
    assert any("p dans [0, 3]" in line and "d dans [0, 2]" in line for line in log)
    search_lines = [line for line in log if line.startswith("Recherche AIC |")]
    assert len(search_lines) == 48
    assert any(line.startswith("Ordre retenu par AIC") for line in log)
    assert any(
        f"(p={metrics['order'][0]}, d={metrics['order'][1]}, "
        f"q={metrics['order'][2]})" in line
        and line.startswith("Ordre retenu par AIC")
        for line in log
    )
    assert "Ordre sélectionné par recherche AIC bornée" in result.generated_code
    assert f"order={tuple(metrics['order'])!r}" in result.generated_code
    compile(result.generated_code, "<arima_auto>", "exec")


# ============================================================================
# Valeurs manquantes et convention temporelle
# ============================================================================


def test_arima_drops_leading_and_trailing_missing(ar1_df: pd.DataFrame) -> None:
    df = ar1_df.copy()
    df.loc[0, "y"] = np.nan
    df.loc[len(df) - 1, "y"] = np.nan
    result = run_arima(df, "date", "y", order=(1, 0, 0))
    assert result.sample_size == len(df) - 2
    assert result.model_metrics["n_obs_dropped"] == 2
    assert any("manquantes" in message for message in result.preprocessing)


def test_arima_rejects_internal_missing(ar1_df: pd.DataFrame) -> None:
    df = ar1_df.copy()
    df.loc[10, "y"] = np.nan
    with pytest.raises(InvalidMethodInputError, match="manquantes internes"):
        run_arima(df, "date", "y", order=(1, 0, 0))


def test_arima_rejects_irregular_frequency(ar1_df: pd.DataFrame) -> None:
    df = ar1_df.drop(index=5).reset_index(drop=True)
    with pytest.raises(InvalidMethodInputError, match="Fréquence"):
        run_arima(df, "date", "y", order=(1, 0, 0))


def test_arima_rejects_non_datetime_time(ar1_df: pd.DataFrame) -> None:
    df = ar1_df.copy()
    df["date"] = df["date"].astype(str)
    with pytest.raises(InvalidMethodInputError, match="datetime"):
        run_arima(df, "date", "y", order=(1, 0, 0))


def test_arima_rejects_non_numeric_value(ar1_df: pd.DataFrame) -> None:
    df = ar1_df.copy()
    df["y"] = df["y"].astype(str)
    with pytest.raises(InvalidMethodInputError, match="numérique"):
        run_arima(df, "date", "y", order=(1, 0, 0))


def test_arima_rejects_constant_series(ar1_df: pd.DataFrame) -> None:
    df = ar1_df.copy()
    df["y"] = 3.0
    with pytest.raises(InvalidMethodInputError, match="constante"):
        run_arima(df, "date", "y", order=(1, 0, 0))
    with pytest.raises(InvalidMethodInputError, match="constante"):
        run_arima(df, "date", "y", order=None)


def test_arima_rejects_too_short_series() -> None:
    df = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=6, freq="MS"),
            "y": [1.0, 2.5, 2.0, 3.5, 4.0, 3.0],
        }
    )
    with pytest.raises(InvalidMethodInputError, match="Observations insuffisantes"):
        run_arima(df, "date", "y", order=(1, 0, 0))


def test_arima_rejects_missing_columns(ar1_df: pd.DataFrame) -> None:
    with pytest.raises(InvalidMethodInputError, match="Variables manquantes"):
        run_arima(ar1_df, "date", "absent", order=(1, 0, 0))


# ============================================================================
# Validation des paramètres
# ============================================================================


@pytest.mark.parametrize(
    ("order", "message"),
    [
        ((1, 0), "exactement trois"),
        ((1, 0, 0, 0), "exactement trois"),
        ("abc", "triplet"),
        (123, "triplet"),
        ((1, 0, -1), "supérieurs ou égaux à 0"),
        ((1.5, 0, 0), "entiers"),
        ((True, 0, 0), "entiers"),
    ],
)
def test_arima_rejects_invalid_order(
    ar1_df: pd.DataFrame, order: object, message: str
) -> None:
    with pytest.raises(InvalidMethodInputError, match=message):
        run_arima(
            ar1_df,
            "date",
            "y",
            order=order,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("seasonal_order", "message"),
    [
        ((1, 0, 0), "exactement quatre"),
        ((0, 0, 0, 0, 0), "exactement quatre"),
        ("bad", "quadruplet"),
        ((1, 0, 0, 0), "période saisonnière"),
        ((0, 0, 0, 1), "période saisonnière"),
        ((0, 0, 0, -1), "supérieurs ou égaux à 0"),
        ((0, 0, 0, 12.0), "entiers"),
        ((True, 0, 0, 12), "entiers"),
    ],
)
def test_arima_rejects_invalid_seasonal_order(
    ar1_df: pd.DataFrame, seasonal_order: object, message: str
) -> None:
    with pytest.raises(InvalidMethodInputError, match=message):
        run_arima(
            ar1_df,
            "date",
            "y",
            order=(1, 0, 0),
            seasonal_order=seasonal_order,  # type: ignore[arg-type]
        )


def test_arima_rejects_invalid_exog_declarations(
    ar1_df: pd.DataFrame, exog_df: pd.DataFrame
) -> None:
    with pytest.raises(InvalidMethodInputError, match="'exog'"):
        run_arima(
            ar1_df, "date", "y", order=(1, 0, 0), exog="x"  # type: ignore[arg-type]
        )
    with pytest.raises(InvalidMethodInputError, match="distinctes"):
        run_arima(
            exog_df, "date", "y", order=(1, 0, 0), exog=["x", "x"]
        )
    with pytest.raises(InvalidMethodInputError, match="série modélisée"):
        run_arima(
            exog_df, "date", "y", order=(1, 0, 0), exog=["y"]
        )
    with pytest.raises(InvalidMethodInputError, match="Variables manquantes"):
        run_arima(
            exog_df, "date", "y", order=(1, 0, 0), exog=["absent"]
        )


def test_arima_rejects_non_numeric_exog(exog_df: pd.DataFrame) -> None:
    df = exog_df.copy()
    df["bad"] = "texte"
    with pytest.raises(InvalidMethodInputError, match="numérique"):
        run_arima(df, "date", "y", order=(1, 0, 0), exog=["bad"])


def test_arima_rejects_internal_missing_exog(exog_df: pd.DataFrame) -> None:
    df = exog_df.copy()
    df.loc[10, "x"] = np.nan
    with pytest.raises(InvalidMethodInputError, match="manquantes internes"):
        run_arima(df, "date", "y", order=(1, 0, 0), exog=["x"])


def test_arima_rejects_empty_order_in_codegen() -> None:
    with pytest.raises(ValueError, match="ordre ARIMA"):
        generate_reproducible_code("arima", {"time": "date", "value": "value"})
