"""Tests unitaires T22.4 : modèles VAR et VECM."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from app.diagnostics.models import Severity
from app.errors import InvalidMethodInputError
from app.results.codegen import generate_reproducible_code
from app.timeseries.var import (
    IRF_PERIODS,
    VAR_SPEC,
    VECM_SPEC,
    run_var,
    run_vecm,
)


def _make_var_df(n: int = 120, seed: int = 20241220) -> pd.DataFrame:
    """Jeu de données multivarié déterministe (120 observations mensuelles).

    ``cause`` et ``effect`` suivent un VAR(2) stationnaire ; ``x`` et ``y``
    sont cointégrées d'ordre 1 par la relation y = 2 x + bruit.
    """
    rng = np.random.default_rng(seed)
    index = pd.date_range("2010-01-01", periods=n, freq="MS")
    burn = 100
    total = n + burn
    a1 = np.array([[0.5, 0.1], [0.1, 0.4]])
    a2 = np.array([[-0.2, 0.0], [0.0, -0.1]])
    values = np.zeros((total, 2))
    noise = rng.normal(0.0, 1.0, size=(total, 2))
    for position in range(2, total):
        values[position] = (
            a1 @ values[position - 1]
            + a2 @ values[position - 2]
            + noise[position]
        )
    cause = values[burn:, 0]
    effect = values[burn:, 1]

    x = np.cumsum(rng.normal(0.02, 1.0, n))
    error = np.zeros(n)
    error[1:] = 0.4 * rng.normal(size=n - 1)
    y = 2.0 * x + error
    return pd.DataFrame(
        {
            "date": index,
            "cause": cause,
            "effect": effect,
            "x": x,
            "y": y,
        }
    )


def _make_explosive_var_df(n: int = 100) -> pd.DataFrame:
    """VAR(1) explosif : la racine dominante a un module > 1."""
    rng = np.random.default_rng(7)
    index = pd.date_range("2010-01-01", periods=n, freq="MS")
    t = np.arange(n, dtype=float)
    first = 1.1**t + rng.normal(0.0, 0.01, n)
    second = 0.5**t + rng.normal(0.0, 0.01, n)
    return pd.DataFrame({"date": index, "first": first, "second": second})


def _make_autocorrelated_var_df(n: int = 120) -> pd.DataFrame:
    """Séries saisonnières déterministes : résidus VAR(1) autocorrélés."""
    rng = np.random.default_rng(3)
    index = pd.date_range("2010-01-01", periods=n, freq="MS")
    t = np.arange(n, dtype=float)
    first = np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0.0, 0.1, n)
    second = np.cos(2.0 * np.pi * t / 12.0) + rng.normal(0.0, 0.1, n)
    return pd.DataFrame({"date": index, "first": first, "second": second})


def _make_explosive_vecm_df(n: int = 120) -> pd.DataFrame:
    """VECM instable : série explosive avec bruit indépendant."""
    rng = np.random.default_rng(5)
    index = pd.date_range("2010-01-01", periods=n, freq="MS")
    t = np.arange(n, dtype=float)
    x = 1.05**t + rng.normal(0.0, 0.1, n)
    y = 2.0 * x + rng.normal(0.0, 0.5, n)
    return pd.DataFrame({"date": index, "x": x, "y": y})


@pytest.fixture(scope="module")
def var_df() -> pd.DataFrame:
    return _make_var_df()


@pytest.fixture(scope="module")
def var_result(var_df: pd.DataFrame):
    return run_var(var_df, "date", ["cause", "effect"], max_lag=2)


@pytest.fixture(scope="module")
def vecm_result(var_df: pd.DataFrame):
    return run_vecm(
        var_df,
        "date",
        ["x", "y"],
        coint_rank=1,
        k_ar_diff=1,
    )


def _irf_lookup(rows: list[dict[str, object]]) -> dict[tuple[int, str, str], float]:
    return {
        (
            int(row["horizon"]),  # type: ignore[arg-type]
            str(row["impulse"]),
            str(row["response"]),
        ): float(row["value"])  # type: ignore[arg-type]
        for row in rows
    }


# ============================================================================
# VAR — ajustement nominal
# ============================================================================


def test_var_spec_and_registration() -> None:
    assert VAR_SPEC.method_id == "var"
    assert VAR_SPEC.family == "timeseries"
    assert VAR_SPEC.phase == 22
    assert VAR_SPEC.r_reference == "vars::VAR"
    assert VAR_SPEC.reference_impl == "statsmodels.tsa.vector_ar.var_model.VAR"


def test_var_nominal_metadata(var_df: pd.DataFrame, var_result) -> None:
    result = var_result
    assert result.method == "var"
    assert result.sample_size == len(var_df)
    assert result.variables["date"] == {"role": "time"}
    assert result.variables["cause"] == {"role": "endog"}
    assert result.variables["effect"] == {"role": "endog"}
    assert result.warnings == []
    assert result.assumptions_checked == list(VAR_SPEC.assumptions)
    assert result.diagnostics == []
    metrics = result.model_metrics
    assert metrics["method_family"] == "timeseries"
    assert metrics["model"] == "var"
    assert metrics["variables"] == ["cause", "effect"]
    assert metrics["n_variables"] == 2
    assert metrics["max_lag"] == 2
    assert metrics["deterministic"] == "const"
    assert metrics["n_obs_total"] == 120
    assert metrics["n_obs_used"] == 118
    assert metrics["n_obs_dropped"] == 0
    assert metrics["frequency"] == "M"
    assert metrics["raw_frequency"] == "MS"
    assert metrics["n_parameters"] == 10
    assert metrics["n_parameters_per_equation"] == 5
    assert metrics["stable"] is True
    assert any("Séries temporelles validées" in message for message in result.execution_log)
    assert any("Modèle VAR" in message for message in result.execution_log)
    assert any("Stabilité du VAR" in message for message in result.execution_log)
    assert any("Ljung-Box" in message for message in result.execution_log)
    assert any(
        "Fonctions de réponse impulsionnelle" in message
        for message in result.execution_log
    )


def test_var_coefficients_and_inference(var_result) -> None:
    result = var_result
    expected_keys = {
        f"{equation}:{regressor}"
        for equation in ("cause", "effect")
        for regressor in ("const", "L1.cause", "L1.effect", "L2.cause", "L2.effect")
    }
    assert set(result.estimates) == expected_keys
    assert set(result.standard_errors) == expected_keys
    assert set(result.p_values) == expected_keys
    assert set(result.confidence_intervals) == expected_keys
    assert set(result.estimates) == set(result.standard_errors) == set(result.p_values)
    for key in expected_keys:
        estimate = result.estimates[key]
        standard_error = result.standard_errors[key]
        p_value = result.p_values[key]
        lower, upper = result.confidence_intervals[key]
        assert math.isfinite(estimate)
        assert math.isfinite(standard_error)
        assert standard_error > 0.0
        assert 0.0 <= p_value <= 1.0
        assert lower < estimate < upper
        assert math.isclose(
            (lower + upper) / 2.0, estimate, rel_tol=1e-12, abs_tol=1e-12
        )


def test_var_information_criteria(var_result) -> None:
    metrics = var_result.model_metrics
    llf = metrics["log_likelihood"]
    n_parameters = metrics["n_parameters"]
    n_obs = metrics["n_obs_used"]
    assert math.isclose(metrics["aic"], -2.0 * llf + 2.0 * n_parameters, rel_tol=1e-12)
    assert math.isclose(
        metrics["bic"],
        -2.0 * llf + math.log(n_obs) * n_parameters,
        rel_tol=1e-12,
    )
    assert math.isclose(
        metrics["hqic"],
        -2.0 * llf + 2.0 * math.log(math.log(n_obs)) * n_parameters,
        rel_tol=1e-12,
    )


def test_var_covariance_and_roots(var_result) -> None:
    metrics = var_result.model_metrics
    covariance = metrics["residual_covariance"]
    assert set(covariance) == {"cause", "effect"}
    assert covariance["cause"]["cause"] > 0.0
    assert covariance["effect"]["effect"] > 0.0
    assert math.isclose(
        covariance["cause"]["effect"],
        covariance["effect"]["cause"],
        rel_tol=1e-12,
        abs_tol=1e-14,
    )
    roots = metrics["roots"]
    assert len(roots) == 4
    moduli = [root["modulus"] for root in roots]
    assert moduli == sorted(moduli, reverse=True)
    assert all(root["modulus"] < 1.0 for root in roots)
    assert metrics["stable"] is True
    for root in roots:
        assert set(root) == {"real", "imag", "modulus"}
        assert math.isfinite(root["real"])
        assert math.isfinite(root["imag"])
        assert math.isclose(
            root["modulus"],
            math.hypot(root["real"], root["imag"]),
            rel_tol=1e-12,
        )


def test_var_residual_diagnostics_format(var_result) -> None:
    metrics = var_result.model_metrics
    ljung_box = metrics["ljung_box"]
    assert set(ljung_box) == {"cause", "effect"}
    for variable in ("cause", "effect"):
        entry = ljung_box[variable]
        assert set(entry) == {
            "statistic",
            "p_value",
            "lags",
            "model_df",
            "alpha",
        }
        assert math.isfinite(entry["statistic"])
        assert entry["statistic"] >= 0.0
        assert 0.0 <= entry["p_value"] <= 1.0
        assert entry["lags"] == 10
        assert entry["model_df"] == 4
        assert entry["alpha"] == 0.05
    whiteness = metrics["whiteness"]
    assert whiteness["method"] == "portmanteau"
    assert math.isfinite(whiteness["statistic"])
    assert whiteness["statistic"] >= 0.0
    assert 0.0 <= whiteness["p_value"] <= 1.0
    assert whiteness["df"] > 0
    assert whiteness["lags"] == 10
    assert whiteness["alpha"] == 0.05


def test_var_irf_tables(var_result) -> None:
    metrics = var_result.model_metrics
    assert metrics["irf_periods"] == IRF_PERIODS
    assert metrics["irf_orthogonalization"] == {
        "method": "cholesky",
        "variable_order": ["cause", "effect"],
    }
    tables = metrics["tables"]
    assert set(tables) == {"irf", "irf_orthogonalized"}
    expected_count = (IRF_PERIODS + 1) * 2 * 2
    for name in ("irf", "irf_orthogonalized"):
        rows = tables[name]
        assert len(rows) == expected_count
        assert all(
            set(row) == {"horizon", "impulse", "response", "value"}
            for row in rows
        )
        assert all(math.isfinite(row["value"]) for row in rows)

    non_orth = _irf_lookup(tables["irf"])
    orth = _irf_lookup(tables["irf_orthogonalized"])
    # Choc non orthogonalisé : identité à l'horizon 0.
    assert non_orth[(0, "cause", "cause")] == pytest.approx(1.0, abs=1e-12)
    assert non_orth[(0, "effect", "effect")] == pytest.approx(1.0, abs=1e-12)
    assert non_orth[(0, "cause", "effect")] == pytest.approx(0.0, abs=1e-12)
    assert non_orth[(0, "effect", "cause")] == pytest.approx(0.0, abs=1e-12)

    # Choc orthogonalisé : Cholesky inférieur de la covariance des résidus.
    covariance = metrics["residual_covariance"]
    scale = math.sqrt(covariance["cause"]["cause"])
    assert orth[(0, "cause", "cause")] == pytest.approx(scale, rel=1e-12)
    assert orth[(0, "effect", "cause")] == pytest.approx(0.0, abs=1e-12)
    assert orth[(0, "effect", "effect")] == pytest.approx(
        math.sqrt(
            covariance["effect"]["effect"]
            - covariance["cause"]["effect"] ** 2 / covariance["cause"]["cause"]
        ),
        rel=1e-12,
    )
    assert orth[(0, "cause", "effect")] == pytest.approx(
        covariance["cause"]["effect"] / scale,
        rel=1e-12,
    )


def test_var_autocorrelated_residuals_trigger_diagnostic() -> None:
    df = _make_autocorrelated_var_df()
    result = run_var(df, "date", ["first", "second"], max_lag=1)
    findings = [
        finding
        for finding in result.diagnostics
        if finding.code == "AUTOCORRELATED_RESIDUALS"
    ]
    assert findings
    assert all(
        finding.severity == Severity.PROBABLE_ISSUE for finding in findings
    )
    assert all(finding.details["test"] == "ljung_box" for finding in findings)
    variables = {finding.details["variable"] for finding in findings}
    assert variables <= {"first", "second"}
    assert all(
        entry["p_value"] < 0.05
        for entry in result.model_metrics["ljung_box"].values()
    )


def test_var_unstable_triggers_non_stationary_series() -> None:
    df = _make_explosive_var_df()
    result = run_var(df, "date", ["first", "second"], max_lag=1)
    assert result.model_metrics["stable"] is False
    assert any(root["modulus"] > 1.0 for root in result.model_metrics["roots"])
    findings = [
        finding
        for finding in result.diagnostics
        if finding.code == "NON_STATIONARY_SERIES"
    ]
    assert len(findings) == 1
    finding = findings[0]
    assert finding.severity == Severity.PROBABLE_ISSUE
    assert finding.details["model"] == "var"
    assert finding.details["stable"] is False
    assert finding.details["variables"] == ["first", "second"]
    assert len(finding.details["roots_modulus"]) == 2
    assert "instable" in finding.message


def test_var_trims_leading_and_trailing_missing(var_df: pd.DataFrame) -> None:
    df = var_df.copy()
    df.loc[0, "cause"] = np.nan
    df.loc[len(df) - 1, "effect"] = np.nan
    result = run_var(df, "date", ["cause", "effect"], max_lag=2)
    metrics = result.model_metrics
    assert metrics["n_obs_total"] == len(df) - 2
    assert metrics["n_obs_dropped"] == 2
    assert metrics["n_obs_used"] == len(df) - 4
    assert result.sample_size == len(df) - 2
    assert any("Suppression de 2 lignes" in message for message in result.preprocessing)


# ============================================================================
# VAR — validations
# ============================================================================


@pytest.mark.parametrize(
    ("variables", "message"),
    [
        ("cause", "séquence de noms"),
        (["cause"], "au moins 2 variables"),
        (["cause", "cause"], "distincts"),
        (["cause", "date"], "colonne temporelle"),
        (["cause", ""], "noms de colonnes non vides"),
    ],
)
def test_var_rejects_invalid_variables(
    var_df: pd.DataFrame, variables: object, message: str
) -> None:
    with pytest.raises(InvalidMethodInputError, match=message):
        run_var(var_df, "date", variables, max_lag=1)  # type: ignore[arg-type]


@pytest.mark.parametrize("max_lag", [0, -1, 1.5, True, "2"])
def test_var_rejects_invalid_max_lag(var_df: pd.DataFrame, max_lag: object) -> None:
    with pytest.raises(InvalidMethodInputError, match="supérieur ou égal à 1"):
        run_var(var_df, "date", ["cause", "effect"], max_lag=max_lag)  # type: ignore[arg-type]


def test_var_rejects_non_datetime_time(var_df: pd.DataFrame) -> None:
    df = var_df.copy()
    df["date"] = df["date"].astype(str)
    with pytest.raises(InvalidMethodInputError, match="datetime"):
        run_var(df, "date", ["cause", "effect"], max_lag=1)


def test_var_rejects_irregular_frequency(var_df: pd.DataFrame) -> None:
    df = var_df.copy()
    df.loc[len(df) - 1, "date"] = df.loc[len(df) - 1, "date"] + pd.DateOffset(months=2)
    with pytest.raises(InvalidMethodInputError, match="Fréquence"):
        run_var(df, "date", ["cause", "effect"], max_lag=1)


def test_var_rejects_internal_missing(var_df: pd.DataFrame) -> None:
    df = var_df.copy()
    df.loc[50, "cause"] = np.nan
    with pytest.raises(InvalidMethodInputError, match="manquantes internes"):
        run_var(df, "date", ["cause", "effect"], max_lag=1)


def test_var_rejects_constant_variable(var_df: pd.DataFrame) -> None:
    df = var_df.copy()
    df["constant"] = 3.0
    with pytest.raises(InvalidMethodInputError, match="constante"):
        run_var(df, "date", ["cause", "constant"], max_lag=1)


def test_var_rejects_insufficient_sample_size(var_df: pd.DataFrame) -> None:
    df = var_df.iloc[:12].copy()
    with pytest.raises(InvalidMethodInputError, match="Observations insuffisantes"):
        run_var(df, "date", ["cause", "effect"], max_lag=1)


def test_var_rejects_insufficient_effective_observations() -> None:
    n = 20
    index = pd.date_range("2020-01-01", periods=n, freq="MS")
    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        {
            "date": index,
            "a": rng.normal(size=n),
            "b": rng.normal(size=n),
        }
    )
    with pytest.raises(InvalidMethodInputError, match="observations effectives"):
        run_var(df, "date", ["a", "b"], max_lag=9)


def test_var_rejects_collinear_design() -> None:
    n = 80
    rng = np.random.default_rng(4)
    x = np.cumsum(rng.normal(size=n))
    df = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
            "x": x,
            "y": 2.0 * x + 1.0,
        }
    )
    with pytest.raises(InvalidMethodInputError, match="Colinéarité"):
        run_var(df, "date", ["x", "y"], max_lag=2)


# ============================================================================
# VECM — ajustement nominal
# ============================================================================


def test_vecm_spec_and_registration() -> None:
    assert VECM_SPEC.method_id == "vecm"
    assert VECM_SPEC.family == "timeseries"
    assert VECM_SPEC.phase == 22
    assert VECM_SPEC.r_reference == "urca::ca.jo"
    assert VECM_SPEC.reference_impl == "statsmodels.tsa.vector_ar.vecm.VECM"


def test_vecm_nominal_metadata(var_df: pd.DataFrame, vecm_result) -> None:
    result = vecm_result
    assert result.method == "vecm"
    assert result.sample_size == len(var_df)
    assert result.variables["date"] == {"role": "time"}
    assert result.variables["x"] == {"role": "endog"}
    assert result.variables["y"] == {"role": "endog"}
    metrics = result.model_metrics
    assert metrics["method_family"] == "timeseries"
    assert metrics["model"] == "vecm"
    assert metrics["variables"] == ["x", "y"]
    assert metrics["n_variables"] == 2
    assert metrics["coint_rank"] == 1
    assert metrics["k_ar_diff"] == 1
    assert metrics["k_ar"] == 2
    assert metrics["deterministic"] == "co"
    assert metrics["beta_normalization"] == "beta[:coint_rank, :] = I"
    assert metrics["n_obs_total"] == 120
    assert metrics["n_obs_used"] == 118
    assert metrics["n_obs_dropped"] == 0
    assert metrics["frequency"] == "M"
    assert metrics["raw_frequency"] == "MS"
    assert math.isfinite(metrics["log_likelihood"])
    assert metrics["stable"] is True
    assert metrics["n_unit_roots"] == 1
    assert metrics["expected_unit_roots"] == 1
    assert metrics["n_explosive_roots"] == 0
    assert result.diagnostics == []
    assert any("Modèle VECM" in message for message in result.execution_log)
    assert any("Stabilité du VECM" in message for message in result.execution_log)
    assert any("Fonctions de réponse impulsionnelle" in message for message in result.execution_log)


def test_vecm_parameters_and_inference(vecm_result) -> None:
    result = vecm_result
    expected_keys = {
        "alpha:x:ect1",
        "alpha:y:ect1",
        "beta:x:ect1",
        "beta:y:ect1",
        "gamma:x:L1.x",
        "gamma:x:L1.y",
        "gamma:y:L1.x",
        "gamma:y:L1.y",
        "det:x:const",
        "det:y:const",
    }
    assert set(result.estimates) == expected_keys
    assert result.estimates["beta:x:ect1"] == pytest.approx(1.0, abs=1e-10)
    assert result.estimates["beta:y:ect1"] == pytest.approx(-0.5, abs=0.1)

    # beta normalisé : pas d'erreur standard ni de p-value rapportée.
    assert set(result.standard_errors) == expected_keys - {
        "beta:x:ect1",
        "beta:y:ect1",
    }
    assert set(result.p_values) == expected_keys - {
        "beta:x:ect1",
        "beta:y:ect1",
    }
    assert set(result.confidence_intervals) == expected_keys - {
        "beta:x:ect1",
        "beta:y:ect1",
    }
    for key, estimate in result.estimates.items():
        assert math.isfinite(estimate)
        if not key.startswith("beta"):
            assert math.isfinite(result.standard_errors[key])
            assert result.standard_errors[key] > 0.0
            assert 0.0 <= result.p_values[key] <= 1.0
            lower, upper = result.confidence_intervals[key]
            assert lower < estimate < upper


def test_vecm_warnings_document_scope_and_normalization(vecm_result) -> None:
    warnings = " ".join(vecm_result.warnings)
    assert vecm_result.warnings
    assert "coint_rank=1" in warnings
    assert "n'est pas testé" in warnings
    assert "normalisés" in warnings
    assert "beta[:coint_rank, :] = I" in warnings


def test_vecm_stability_and_covariance(vecm_result) -> None:
    metrics = vecm_result.model_metrics
    roots = metrics["roots"]
    assert len(roots) == 4
    moduli = [root["modulus"] for root in roots]
    assert moduli == sorted(moduli, reverse=True)
    unit_roots = [root for root in roots if root["is_unit_root"]]
    assert len(unit_roots) == 1
    assert unit_roots[0]["modulus"] == pytest.approx(1.0, abs=1e-5)
    assert all(
        root["modulus"] <= 1.0 + metrics["unit_root_tolerance"]
        for root in roots
    )
    for root in roots:
        assert set(root) == {"real", "imag", "modulus", "is_unit_root"}
        assert isinstance(root["is_unit_root"], bool)
    covariance = metrics["residual_covariance"]
    assert set(covariance) == {"x", "y"}
    assert covariance["x"]["x"] > 0.0
    assert covariance["y"]["y"] > 0.0
    assert math.isclose(
        covariance["x"]["y"],
        covariance["y"]["x"],
        rel_tol=1e-12,
        abs_tol=1e-14,
    )
    assert "beta_inference_note" in metrics
    assert "non standard" in metrics["beta_inference_note"]


def test_vecm_residual_diagnostics_format(vecm_result) -> None:
    metrics = vecm_result.model_metrics
    ljung_box = metrics["ljung_box"]
    assert set(ljung_box) == {"x", "y"}
    for variable in ("x", "y"):
        entry = ljung_box[variable]
        assert math.isfinite(entry["statistic"])
        assert 0.0 <= entry["p_value"] <= 1.0
        assert entry["lags"] == 10
        assert entry["model_df"] == 3
        assert entry["alpha"] == 0.05
    whiteness = metrics["whiteness"]
    assert whiteness["method"] == "portmanteau"
    assert math.isfinite(whiteness["statistic"])
    assert 0.0 <= whiteness["p_value"] <= 1.0
    assert whiteness["df"] > 0
    assert whiteness["lags"] == 10


def test_vecm_irf_tables(vecm_result) -> None:
    metrics = vecm_result.model_metrics
    assert metrics["irf_periods"] == IRF_PERIODS
    assert metrics["irf_orthogonalization"] == {
        "method": "cholesky",
        "variable_order": ["x", "y"],
    }
    tables = metrics["tables"]
    expected_count = (IRF_PERIODS + 1) * 2 * 2
    for name in ("irf", "irf_orthogonalized"):
        rows = tables[name]
        assert len(rows) == expected_count
        assert all(math.isfinite(row["value"]) for row in rows)
    non_orth = _irf_lookup(tables["irf"])
    orth = _irf_lookup(tables["irf_orthogonalized"])
    assert non_orth[(0, "x", "x")] == pytest.approx(1.0, abs=1e-12)
    assert non_orth[(0, "y", "y")] == pytest.approx(1.0, abs=1e-12)
    assert non_orth[(0, "x", "y")] == pytest.approx(0.0, abs=1e-12)
    assert non_orth[(0, "y", "x")] == pytest.approx(0.0, abs=1e-12)
    assert orth[(0, "x", "x")] > 0.0
    assert orth[(0, "y", "x")] == pytest.approx(0.0, abs=1e-12)
    assert orth[(0, "x", "y")] > 0.0
    assert orth[(0, "y", "y")] > 0.0


def test_vecm_k_ar_diff_zero(var_df: pd.DataFrame) -> None:
    result = run_vecm(
        var_df,
        "date",
        ["x", "y"],
        coint_rank=1,
        k_ar_diff=0,
    )
    assert result.model_metrics["k_ar_diff"] == 0
    assert result.model_metrics["k_ar"] == 1
    assert result.model_metrics["stable"] is True
    assert not any(key.startswith("gamma") for key in result.estimates)
    assert "alpha:x:ect1" in result.estimates
    assert "det:x:const" in result.estimates
    assert result.model_metrics["ljung_box"]["x"]["model_df"] == 1


def test_vecm_unstable_triggers_non_stationary_series() -> None:
    df = _make_explosive_vecm_df()
    result = run_vecm(df, "date", ["x", "y"], coint_rank=1, k_ar_diff=1)
    assert result.model_metrics["stable"] is False
    assert result.model_metrics["n_explosive_roots"] >= 1
    findings = [
        finding
        for finding in result.diagnostics
        if finding.code == "NON_STATIONARY_SERIES"
    ]
    assert len(findings) == 1
    finding = findings[0]
    assert finding.severity == Severity.PROBABLE_ISSUE
    assert finding.details["model"] == "vecm"
    assert finding.details["stable"] is False
    assert finding.details["n_explosive_roots"] >= 1
    assert "VECM" in finding.message


# ============================================================================
# VECM — validations
# ============================================================================


@pytest.mark.parametrize(
    ("variables", "message"),
    [
        ("x", "séquence de noms"),
        (["x"], "au moins 2 variables"),
        (["x", "x"], "distincts"),
        (["x", "date"], "colonne temporelle"),
    ],
)
def test_vecm_rejects_invalid_variables(
    var_df: pd.DataFrame, variables: object, message: str
) -> None:
    with pytest.raises(InvalidMethodInputError, match=message):
        run_vecm(
            var_df,
            "date",
            variables,  # type: ignore[arg-type]
            coint_rank=1,
            k_ar_diff=1,
        )


@pytest.mark.parametrize("coint_rank", [0, -1, 1.5, True, "1"])
def test_vecm_rejects_invalid_coint_rank(
    var_df: pd.DataFrame, coint_rank: object
) -> None:
    with pytest.raises(InvalidMethodInputError, match="supérieur ou égal à 1"):
        run_vecm(
            var_df,
            "date",
            ["x", "y"],
            coint_rank=coint_rank,  # type: ignore[arg-type]
            k_ar_diff=1,
        )


def test_vecm_rejects_full_rank(var_df: pd.DataFrame) -> None:
    with pytest.raises(InvalidMethodInputError, match="strictement inférieur"):
        run_vecm(var_df, "date", ["x", "y"], coint_rank=2, k_ar_diff=1)


@pytest.mark.parametrize("k_ar_diff", [-1, 1.5, True, "1"])
def test_vecm_rejects_invalid_k_ar_diff(
    var_df: pd.DataFrame, k_ar_diff: object
) -> None:
    with pytest.raises(InvalidMethodInputError, match="supérieur ou égal à 0"):
        run_vecm(
            var_df,
            "date",
            ["x", "y"],
            coint_rank=1,
            k_ar_diff=k_ar_diff,  # type: ignore[arg-type]
        )


def test_vecm_rejects_constant_variable(var_df: pd.DataFrame) -> None:
    df = var_df.copy()
    df["constant"] = 1.0
    with pytest.raises(InvalidMethodInputError, match="constante"):
        run_vecm(df, "date", ["x", "constant"], coint_rank=1, k_ar_diff=1)


def test_vecm_rejects_insufficient_sample_size(var_df: pd.DataFrame) -> None:
    df = var_df.iloc[:12].copy()
    with pytest.raises(InvalidMethodInputError, match="Observations insuffisantes"):
        run_vecm(df, "date", ["x", "y"], coint_rank=1, k_ar_diff=1)


def test_vecm_rejects_insufficient_effective_observations() -> None:
    n = 20
    rng = np.random.default_rng(2)
    x = np.cumsum(rng.normal(size=n))
    df = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
            "x": x,
            "y": 2.0 * x + rng.normal(0.0, 0.5, n),
        }
    )
    with pytest.raises(InvalidMethodInputError, match="observations effectives"):
        run_vecm(df, "date", ["x", "y"], coint_rank=1, k_ar_diff=6)


def test_vecm_rejects_collinear_design() -> None:
    n = 80
    rng = np.random.default_rng(6)
    x = np.cumsum(rng.normal(size=n))
    df = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
            "x": x,
            "y": 2.0 * x + 1.0,
        }
    )
    with pytest.raises(InvalidMethodInputError, match="Colinéarité"):
        run_vecm(df, "date", ["x", "y"], coint_rank=1, k_ar_diff=1)


def test_vecm_rejects_internal_missing(var_df: pd.DataFrame) -> None:
    df = var_df.copy()
    df.loc[40, "y"] = np.nan
    with pytest.raises(InvalidMethodInputError, match="manquantes internes"):
        run_vecm(df, "date", ["x", "y"], coint_rank=1, k_ar_diff=1)


# ============================================================================
# Code généré
# ============================================================================


def test_generated_var_code_compiles(var_df: pd.DataFrame) -> None:
    result = run_var(var_df, "date", ["cause", "effect"], max_lag=2)
    code = result.generated_code
    assert "Modèle VAR ajusté" in code
    assert "VAR(data).fit(2)" in code
    assert "Ljung-Box" in code
    assert "irf(" in code
    compile(code, "<var>", "exec")


def test_generated_vecm_code_compiles(var_df: pd.DataFrame) -> None:
    result = run_vecm(var_df, "date", ["x", "y"], coint_rank=1, k_ar_diff=1)
    code = result.generated_code
    assert "Modèle VECM ajusté" in code
    assert "k_ar_diff=1" in code
    assert "coint_rank=1" in code
    assert "deterministic='co'" in code
    assert "irf(" in code
    compile(code, "<vecm>", "exec")


def test_codegen_registry_var_and_vecm() -> None:
    var_code = generate_reproducible_code(
        "var",
        {
            "time": "date",
            "variables": ["cause", "effect"],
            "max_lag": 2,
        },
    )
    vecm_code = generate_reproducible_code(
        "vecm",
        {
            "time": "date",
            "variables": ["x", "y"],
            "coint_rank": 1,
            "k_ar_diff": 1,
        },
    )
    compile(var_code, "<var_registry>", "exec")
    compile(vecm_code, "<vecm_registry>", "exec")
    assert "VAR(data).fit(2)" in var_code
    assert "coint_rank=1" in vecm_code


@pytest.mark.parametrize(
    ("params", "message"),
    [
        (
            {"time": "date", "variables": ["cause"], "max_lag": 1},
            "au moins deux variables",
        ),
        (
            {"time": "date", "variables": ["cause", "effect"], "max_lag": 0},
            "max_lag",
        ),
    ],
)
def test_var_codegen_rejects_invalid_params(
    params: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        generate_reproducible_code("var", params)


@pytest.mark.parametrize(
    ("params", "message"),
    [
        (
            {
                "time": "date",
                "variables": ["x"],
                "coint_rank": 1,
                "k_ar_diff": 1,
            },
            "au moins deux variables",
        ),
        (
            {
                "time": "date",
                "variables": ["x", "y"],
                "coint_rank": 2,
                "k_ar_diff": 1,
            },
            "strictement inférieur",
        ),
        (
            {
                "time": "date",
                "variables": ["x", "y"],
                "coint_rank": 1,
                "k_ar_diff": -1,
            },
            "k_ar_diff",
        ),
    ],
)
def test_vecm_codegen_rejects_invalid_params(
    params: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        generate_reproducible_code("vecm", params)
