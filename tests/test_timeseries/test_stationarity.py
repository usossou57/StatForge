"""Tests unitaires T22.2 : stationnarité, cointégration et causalité de Granger."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from app.diagnostics.models import Severity
from app.errors import InvalidMethodInputError
from app.timeseries.stationarity import (
    run_adf_test,
    run_cointegration_test,
    run_granger_causality,
    run_kpss_test,
)
from app.timeseries.validation import validate_multivariate_timeseries


def _make_series(
    n: int = 120,
    seed: int = 20241220,
) -> pd.DataFrame:
    """Jeu de données multivarié déterministe (120 observations mensuelles)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    index = pd.date_range("2010-01-01", periods=n, freq="MS")

    rw = np.cumsum(rng.normal(0.05, 1.0, n))
    x = np.cumsum(rng.normal(0.02, 1.0, n))
    noise = np.zeros(n)
    noise[1:] = 0.4 * rng.normal(size=n - 1)
    y = 2.0 * x + noise

    # Deux marches aléatoires indépendantes (non cointégrées).
    x_ind = np.cumsum(rng.normal(0.0, 1.0, n))
    y_ind = np.cumsum(rng.normal(0.0, 1.0, n))

    cause = np.zeros(n)
    effect = np.zeros(n)
    for position in range(1, n):
        cause[position] = 0.7 * cause[position - 1] + rng.normal()
        effect[position] = (
            0.5 * effect[position - 1] + 0.8 * cause[position - 1] + rng.normal()
        )

    stationary = (
        1.5 * np.sin(2.0 * np.pi * t / 12.0)
        + 0.5 * np.cos(2.0 * np.pi * t / 12.0)
        + 0.2 * rng.normal(size=n)
    )
    return pd.DataFrame(
        {
            "date": index,
            "rw": rw,
            "stationary": stationary,
            "x": x,
            "y": y,
            "x_ind": x_ind,
            "y_ind": y_ind,
            "cause": cause,
            "effect": effect,
        }
    )


@pytest.fixture(scope="module")
def ts_df() -> pd.DataFrame:
    return _make_series()


# ============================================================================
# Validation multivariée
# ============================================================================


def test_multivariate_validation_nominal() -> None:
    df = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=6, freq="MS"),
            "a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "b": [2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        }
    )
    validated = validate_multivariate_timeseries(df, "date", ["a", "b"])
    assert validated.variables == ["a", "b"]
    assert validated.frequency == "M"
    assert validated.raw_frequency == "MS"
    assert validated.n_obs_dropped == 0
    assert list(validated.frame.columns) == ["a", "b"]
    assert validated.frame.index.is_monotonic_increasing


def test_multivariate_validation_sorts_and_drops_edges() -> None:
    df = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=6, freq="MS"),
            "a": [np.nan, 2.0, 3.0, 4.0, 5.0, 6.0],
            "b": [1.0, 2.0, 3.0, 4.0, 5.0, np.nan],
        }
    ).iloc[::-1]
    validated = validate_multivariate_timeseries(df, "date", ["a", "b"])
    assert validated.n_obs_dropped == 2
    assert len(validated.frame) == 4
    assert list(validated.frame["a"]) == [2.0, 3.0, 4.0, 5.0]
    assert any("Tri chronologique" in message for message in validated.preprocessing)


def test_multivariate_validation_rejects_internal_missing() -> None:
    df = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=6, freq="MS"),
            "a": [1.0, np.nan, 3.0, 4.0, 5.0, 6.0],
            "b": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        }
    )
    with pytest.raises(InvalidMethodInputError, match="manquantes internes"):
        validate_multivariate_timeseries(df, "date", ["a", "b"])


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"variables": []}, "Au moins une variable"),
        ({"variables": ["a", "a"]}, "distincts"),
        ({"variables": ["a", "absent"]}, "Variables manquantes"),
        ({"a": ["x"] * 6}, "numérique"),
        ({"date": list("abcdef")}, "datetime"),
    ],
)
def test_multivariate_validation_rejects_invalid_inputs(
    overrides: dict[str, object],
    message: str,
) -> None:
    data: dict[str, object] = {
        "date": pd.date_range("2020-01-01", periods=6, freq="MS"),
        "a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "b": [2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
    }
    variables = ["a", "b"]
    for key, value in overrides.items():
        if key == "variables":
            variables = value  # type: ignore[assignment]
        else:
            data[key] = value
    df = pd.DataFrame(data)
    with pytest.raises(InvalidMethodInputError, match=message):
        validate_multivariate_timeseries(df, "date", variables)


def test_multivariate_validation_rejects_irregular_frequency() -> None:
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2020-01-01", "2020-02-01", "2020-04-01", "2020-05-01"]
            ),
            "a": [1.0, 2.0, 3.0, 4.0],
            "b": [2.0, 3.0, 4.0, 5.0],
        }
    )
    with pytest.raises(InvalidMethodInputError, match="Fréquence"):
        validate_multivariate_timeseries(df, "date", ["a", "b"])


# ============================================================================
# ADF
# ============================================================================


def test_adf_non_stationary_triggers_diagnostic(ts_df: pd.DataFrame) -> None:
    result = run_adf_test(ts_df, "date", "rw", regression="ct")
    assert result.method == "adf_test"
    assert result.estimates["p_value"] >= 0.05
    assert result.p_values == {"overall": result.estimates["p_value"]}
    assert result.model_metrics["test"] == "adf"
    assert result.model_metrics["regression"] == "ct"
    assert set(result.model_metrics["critical_values"]) == {"1%", "5%", "10%"}
    codes = [finding.code for finding in result.diagnostics]
    assert codes == ["NON_STATIONARY_SERIES"]
    assert result.diagnostics[0].severity == Severity.PROBABLE_ISSUE
    assert result.diagnostics[0].details["test"] == "adf"


def test_adf_stationary_no_diagnostic(ts_df: pd.DataFrame) -> None:
    result = run_adf_test(ts_df, "date", "stationary", regression="c")
    assert result.estimates["p_value"] < 0.05
    assert result.diagnostics == []


def test_adf_fixed_lags_when_autolag_none(ts_df: pd.DataFrame) -> None:
    result = run_adf_test(
        ts_df, "date", "rw", regression="ct", maxlag=4, autolag=None
    )
    assert result.estimates["n_lags"] == 4
    assert result.model_metrics["autolag"] is None
    assert result.model_metrics["maxlag"] == 4
    assert "ic_best" not in result.estimates


def test_adf_with_autolag_records_ic_best(ts_df: pd.DataFrame) -> None:
    result = run_adf_test(ts_df, "date", "rw", regression="ct", autolag="AIC")
    assert math.isfinite(result.estimates["ic_best"])
    assert result.estimates["n_lags"] >= 0


@pytest.mark.parametrize("regression", ["c", "ct", "ctt", "n"])
def test_adf_accepts_supported_regressions(
    ts_df: pd.DataFrame, regression: str
) -> None:
    result = run_adf_test(ts_df, "date", "rw", regression=regression)
    assert result.model_metrics["regression"] == regression
    assert math.isfinite(result.estimates["statistic"])


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"regression": "bad"}, "Spécification ADF invalide"),
        ({"maxlag": -1}, "supérieur ou égal à 0"),
        ({"maxlag": 1.5}, "entier"),
        ({"autolag": "bad"}, "Critère 'autolag' invalide"),
    ],
)
def test_adf_rejects_invalid_parameters(
    ts_df: pd.DataFrame, kwargs: dict[str, object], message: str
) -> None:
    with pytest.raises(InvalidMethodInputError, match=message):
        run_adf_test(ts_df, "date", "rw", **kwargs)  # type: ignore[arg-type]


def test_adf_rejects_constant_series() -> None:
    df = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=20, freq="MS"),
            "value": [5.0] * 20,
        }
    )
    with pytest.raises(InvalidMethodInputError, match="constante"):
        run_adf_test(df, "date", "value")


def test_adf_rejects_too_short_series() -> None:
    df = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=5, freq="MS"),
            "value": [1.0, 2.0, 3.0, 2.0, 4.0],
        }
    )
    with pytest.raises(InvalidMethodInputError, match="Observations insuffisantes"):
        run_adf_test(df, "date", "value")


# ============================================================================
# KPSS
# ============================================================================


def test_kpss_non_stationary_triggers_diagnostic(ts_df: pd.DataFrame) -> None:
    result = run_kpss_test(ts_df, "date", "rw", regression="c", nlags=4)
    assert result.method == "kpss_test"
    assert result.estimates["p_value"] < 0.05
    assert result.p_values == {"overall": result.estimates["p_value"]}
    codes = [finding.code for finding in result.diagnostics]
    assert codes == ["NON_STATIONARY_SERIES"]
    assert result.diagnostics[0].details["null_hypothesis"] == "stationarity"
    # La p-value bornée à 0,01 doit être signalée.
    assert any("borne" in warning for warning in result.warnings)


def test_kpss_stationary_no_diagnostic(ts_df: pd.DataFrame) -> None:
    result = run_kpss_test(ts_df, "date", "stationary", regression="c")
    assert result.estimates["p_value"] >= 0.05
    assert result.diagnostics == []


def test_kpss_trend_regression(ts_df: pd.DataFrame) -> None:
    result = run_kpss_test(ts_df, "date", "stationary", regression="ct")
    assert result.model_metrics["regression"] == "ct"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"regression": "n"}, "Spécification KPSS invalide"),
        ({"nlags": "bad"}, "Valeur invalide pour 'nlags'"),
        ({"nlags": 0}, "supérieur ou égal à 1"),
        ({"nlags": 1.5}, "entier"),
    ],
)
def test_kpss_rejects_invalid_parameters(
    ts_df: pd.DataFrame, kwargs: dict[str, object], message: str
) -> None:
    with pytest.raises(InvalidMethodInputError, match=message):
        run_kpss_test(ts_df, "date", "rw", **kwargs)  # type: ignore[arg-type]


def test_kpss_rejects_constant_series() -> None:
    df = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=20, freq="MS"),
            "value": [3.0] * 20,
        }
    )
    with pytest.raises(InvalidMethodInputError, match="constante"):
        run_kpss_test(df, "date", "value")


def test_kpss_rejects_too_short_series() -> None:
    df = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=5, freq="MS"),
            "value": [1.0, 2.0, 3.0, 2.0, 4.0],
        }
    )
    with pytest.raises(InvalidMethodInputError, match="Observations insuffisantes"):
        run_kpss_test(df, "date", "value")


# ============================================================================
# Cointégration
# ============================================================================


def test_cointegration_engle_granger_cointegrated(
    ts_df: pd.DataFrame,
) -> None:
    result = run_cointegration_test(
        ts_df,
        "date",
        ["y", "x"],
        method="engle_granger",
        trend="c",
        maxlag=4,
        autolag=None,
    )
    assert result.method == "cointegration_test"
    assert result.model_metrics["method"] == "engle_granger"
    assert result.estimates["p_value"] < 0.05
    assert result.diagnostics == []
    assert set(result.model_metrics["critical_values"]) == {"1%", "5%", "10%"}


def test_cointegration_engle_granger_no_cointegration(
    ts_df: pd.DataFrame,
) -> None:
    result = run_cointegration_test(
        ts_df,
        "date",
        ["y_ind", "x_ind"],
        method="engle_granger",
    )
    assert result.estimates["p_value"] >= 0.05
    codes = [finding.code for finding in result.diagnostics]
    assert codes == ["NON_STATIONARY_SERIES"]
    assert result.diagnostics[0].details["method"] == "engle_granger"


def test_cointegration_auto_selects_engle_granger_for_two_variables(
    ts_df: pd.DataFrame,
) -> None:
    result = run_cointegration_test(ts_df, "date", ["y", "x"])
    assert result.model_metrics["method"] == "engle_granger"


def test_cointegration_auto_selects_johansen_for_three_variables(
    ts_df: pd.DataFrame,
) -> None:
    result = run_cointegration_test(ts_df, "date", ["y", "x", "rw"])
    assert result.model_metrics["method"] == "johansen"


def test_cointegration_johansen_cointegrated_rank(ts_df: pd.DataFrame) -> None:
    result = run_cointegration_test(
        ts_df,
        "date",
        ["y", "x", "rw"],
        method="johansen",
        trend="c",
        k_ar_diff=1,
    )
    assert result.model_metrics["method"] == "johansen"
    assert result.estimates["cointegration_rank"] >= 1
    assert result.diagnostics == []
    rows = result.model_metrics["tables"]["johansen"]
    assert len(rows) == 3
    assert rows[0]["hypothesis"] == "r <= 0"
    assert set(rows[0]) >= {
        "trace_statistic",
        "max_eigen_statistic",
        "trace_crit_95",
        "reject_5pct",
    }


def test_cointegration_johansen_no_cointegration(ts_df: pd.DataFrame) -> None:
    result = run_cointegration_test(
        ts_df,
        "date",
        ["x_ind", "y_ind", "rw"],
        method="johansen",
        trend="c",
    )
    assert result.estimates["cointegration_rank"] == 0
    codes = [finding.code for finding in result.diagnostics]
    assert codes == ["NON_STATIONARY_SERIES"]
    assert result.diagnostics[0].details["method"] == "johansen"


def test_cointegration_engle_granger_trend_n_skips_critical_values(
    ts_df: pd.DataFrame,
) -> None:
    result = run_cointegration_test(
        ts_df, "date", ["y", "x"], method="engle_granger", trend="n"
    )
    assert result.model_metrics["trend"] == "n"
    assert result.model_metrics["critical_values"] == {}


def test_cointegration_rejects_engle_granger_with_three_variables(
    ts_df: pd.DataFrame,
) -> None:
    with pytest.raises(InvalidMethodInputError, match="bivarié"):
        run_cointegration_test(
            ts_df, "date", ["y", "x", "rw"], method="engle_granger"
        )


def test_cointegration_rejects_single_variable(ts_df: pd.DataFrame) -> None:
    with pytest.raises(InvalidMethodInputError, match="au moins deux variables"):
        run_cointegration_test(ts_df, "date", ["y"])


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"method": "bad"}, "Méthode de cointégration invalide"),
        ({"trend": "bad"}, "Spécification 'bad' invalide"),
        (
            {"method": "johansen", "variables": ["y", "x", "rw"], "trend": "ctt"},
            "Spécification 'ctt' invalide",
        ),
        ({"k_ar_diff": -1}, "supérieur ou égal à 0"),
    ],
)
def test_cointegration_rejects_invalid_parameters(
    ts_df: pd.DataFrame,
    kwargs: dict[str, object],
    message: str,
) -> None:
    variables = kwargs.pop("variables", ["y", "x"])
    with pytest.raises(InvalidMethodInputError, match=message):
        run_cointegration_test(
            ts_df,
            "date",
            variables,  # type: ignore[arg-type]
            **kwargs,  # type: ignore[arg-type]
        )


def test_cointegration_rejects_constant_variable(ts_df: pd.DataFrame) -> None:
    df = ts_df.copy()
    df["constant"] = 1.0
    with pytest.raises(InvalidMethodInputError, match="constante"):
        run_cointegration_test(df, "date", ["y", "constant"])


def test_cointegration_rejects_internal_missing(ts_df: pd.DataFrame) -> None:
    df = ts_df.copy()
    df.loc[10, "y"] = np.nan
    with pytest.raises(InvalidMethodInputError, match="manquantes internes"):
        run_cointegration_test(df, "date", ["y", "x"])


# ============================================================================
# Granger
# ============================================================================


def test_granger_causality_detects_predictive_causality(
    ts_df: pd.DataFrame,
) -> None:
    result = run_granger_causality(ts_df, "date", "cause", "effect", max_lag=2)
    assert result.method == "granger_causality"
    assert result.p_values["lag_1"] < 0.05
    assert result.p_values["lag_2"] < 0.05
    assert result.estimates["best_lag"] in {1, 2}
    rows = result.model_metrics["tables"]["granger_tests"]
    assert [row["lag"] for row in rows] == [1, 2]
    assert all(row["f_statistic"] > 0 for row in rows)
    assert result.diagnostics == []


def test_granger_causality_warns_not_causal(ts_df: pd.DataFrame) -> None:
    result = run_granger_causality(ts_df, "date", "cause", "effect", max_lag=1)
    assert len(result.warnings) == 1
    assert "ne démontre pas une relation causale" in result.warnings[0]


def test_granger_causality_reverse_direction_not_significant(
    ts_df: pd.DataFrame,
) -> None:
    result = run_granger_causality(ts_df, "date", "effect", "cause", max_lag=1)
    assert result.p_values["lag_1"] >= 0.05


@pytest.mark.parametrize("max_lag", [0, -1, 1.5, True])
def test_granger_rejects_invalid_max_lag(
    ts_df: pd.DataFrame, max_lag: object
) -> None:
    with pytest.raises(InvalidMethodInputError, match="supérieur ou égal à 1"):
        run_granger_causality(
            ts_df, "date", "cause", "effect", max_lag=max_lag  # type: ignore[arg-type]
        )


def test_granger_rejects_insufficient_observations() -> None:
    df = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=12, freq="MS"),
            "cause": np.arange(12, dtype=float),
            "effect": np.arange(12, dtype=float) ** 2,
        }
    )
    with pytest.raises(InvalidMethodInputError, match="Observations insuffisantes"):
        run_granger_causality(df, "date", "cause", "effect", max_lag=4)


def test_granger_rejects_identical_variables(ts_df: pd.DataFrame) -> None:
    with pytest.raises(InvalidMethodInputError, match="distincts"):
        run_granger_causality(ts_df, "date", "cause", "cause", max_lag=1)


def test_granger_rejects_constant_variable(ts_df: pd.DataFrame) -> None:
    df = ts_df.copy()
    df["constant"] = 2.0
    with pytest.raises(InvalidMethodInputError, match="constante"):
        run_granger_causality(df, "date", "constant", "effect", max_lag=1)


def test_granger_rejects_internal_missing(ts_df: pd.DataFrame) -> None:
    df = ts_df.copy()
    df.loc[20, "effect"] = np.nan
    with pytest.raises(InvalidMethodInputError, match="manquantes internes"):
        run_granger_causality(df, "date", "cause", "effect", max_lag=1)


# ============================================================================
# Code généré
# ============================================================================


def test_generated_code_compiles(ts_df: pd.DataFrame) -> None:
    results = [
        run_adf_test(ts_df, "date", "rw"),
        run_kpss_test(ts_df, "date", "rw"),
        run_cointegration_test(ts_df, "date", ["y", "x"]),
        run_cointegration_test(ts_df, "date", ["y", "x", "rw"], method="johansen"),
        run_granger_causality(ts_df, "date", "cause", "effect", max_lag=2),
    ]
    for result in results:
        assert result.generated_code.strip()
        compile(result.generated_code, f"<{result.method}>", "exec")
