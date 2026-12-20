"""Tests unitaires T22.5 : modèle GARCH / ARCH."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from app.diagnostics.models import Severity
from app.errors import InvalidMethodInputError
from app.results.codegen import generate_reproducible_code
from app.timeseries.garch import GARCH_SPEC, run_garch


def _make_garch_df(n: int = 400, seed: int = 23) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    burn = 200
    total = n + burn
    omega, alpha, beta, mu = 0.02, 0.08, 0.90, 0.5
    z = rng.normal(size=total)
    h = np.empty(total)
    eps = np.empty(total)
    h[0] = omega / (1.0 - alpha - beta)
    eps[0] = mu + math.sqrt(h[0]) * z[0]
    for t in range(1, total):
        h[t] = omega + alpha * (eps[t - 1] - mu) ** 2 + beta * h[t - 1]
        eps[t] = mu + math.sqrt(h[t]) * z[t]
    value = eps[burn:]
    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "value": value,
        }
    )


@pytest.fixture(scope="module")
def garch_df() -> pd.DataFrame:
    return _make_garch_df()


@pytest.fixture(scope="module")
def garch_result(garch_df: pd.DataFrame):
    return run_garch(garch_df, "date", "value", p=1, q=1, mean="Constant", dist="normal")


def test_garch_spec_and_registration() -> None:
    assert GARCH_SPEC.method_id == "garch"
    assert GARCH_SPEC.family == "timeseries"
    assert GARCH_SPEC.phase == 22
    assert GARCH_SPEC.r_reference == "rugarch::ugarchfit"
    assert GARCH_SPEC.reference_impl == "arch.univariate.arch_model"
    assert GARCH_SPEC.extra == "timeseries"


def test_garch_nominal_metadata(garch_df: pd.DataFrame, garch_result) -> None:
    result = garch_result
    assert result.method == "garch"
    assert result.sample_size == len(garch_df)
    assert result.variables["date"] == {"role": "time"}
    assert result.variables["value"] == {"role": "value"}
    assert result.assumptions_checked == list(GARCH_SPEC.assumptions)
    metrics = result.model_metrics
    assert metrics["method_family"] == "timeseries"
    assert metrics["model"] == "garch"
    assert metrics["p"] == 1
    assert metrics["q"] == 1
    assert metrics["mean"] == "Constant"
    assert metrics["dist"] == "normal"
    assert metrics["n_obs_used"] == len(garch_df)
    assert metrics["n_obs_dropped"] == 0
    assert metrics["frequency"] == "D"
    assert metrics["converged"] is True
    assert any("Modèle GARCH ajusté" in message for message in result.execution_log)
    assert any("Ljung-Box" in message for message in result.execution_log)


def test_garch_estimates_and_inference(garch_result) -> None:
    result = garch_result
    for key in ("mu", "omega", "alpha[1]", "beta[1]"):
        assert key in result.estimates
        estimate = result.estimates[key]
        se = result.standard_errors[key]
        p_value = result.p_values[key]
        lower, upper = result.confidence_intervals[key]
        assert math.isfinite(estimate)
        assert math.isfinite(se)
        assert se > 0.0
        assert 0.0 <= p_value <= 1.0
        assert lower < estimate < upper
        assert math.isclose((lower + upper) / 2.0, estimate, rel_tol=1e-6, abs_tol=1e-6)

    # Série construite avec mu=0.5, omega=0.02, alpha=0.08, beta=0.90
    assert result.estimates["mu"] == pytest.approx(0.5, abs=0.2)
    assert 0.0 < result.estimates["omega"] < 0.5
    assert 0.0 < result.estimates["alpha[1]"] < 0.5
    assert 0.5 < result.estimates["beta[1]"] < 1.0


def test_garch_metrics(garch_result) -> None:
    metrics = garch_result.model_metrics
    llf = metrics["log_likelihood"]
    aic = metrics["aic"]
    bic = metrics["bic"]
    n = metrics["n_obs_used"]
    k = len(garch_result.estimates)
    assert math.isfinite(llf)
    assert math.isfinite(aic)
    assert math.isfinite(bic)
    assert math.isclose(aic, -2.0 * llf + 2.0 * k, rel_tol=1e-10)
    assert math.isclose(bic, -2.0 * llf + k * math.log(n), rel_tol=1e-10)
    persistence = metrics["persistence"]
    assert persistence is not None
    assert math.isclose(
        persistence,
        garch_result.estimates["alpha[1]"] + garch_result.estimates["beta[1]"],
        rel_tol=1e-12,
    )
    assert 0.0 < persistence < 1.2


def test_garch_ljung_box_and_arch_lm(garch_result) -> None:
    ljung = garch_result.model_metrics["ljung_box"]
    assert set(ljung) == {"statistic", "p_value", "lags", "model_df", "alpha"}
    assert math.isfinite(ljung["statistic"])
    assert 0.0 <= ljung["p_value"] <= 1.0
    assert ljung["lags"] >= 1
    assert ljung["model_df"] == 2
    assert ljung["alpha"] == 0.05

    arch_lm = garch_result.model_metrics["arch_lm"]
    assert arch_lm is not None
    assert {"statistic", "p_value", "lags", "alpha"} <= set(arch_lm)
    assert math.isfinite(arch_lm["statistic"])
    assert 0.0 <= arch_lm["p_value"] <= 1.0


def test_garch_trims_leading_and_trailing_missing(garch_df: pd.DataFrame) -> None:
    df = garch_df.copy()
    df.loc[0, "value"] = np.nan
    df.loc[len(df) - 1, "value"] = np.nan
    result = run_garch(df, "date", "value")
    assert result.model_metrics["n_obs_dropped"] == 2
    assert result.sample_size == len(df) - 2
    assert any("Suppression de 2 lignes" in msg for msg in result.preprocessing)


def test_garch_rejects_internal_missing(garch_df: pd.DataFrame) -> None:
    df = garch_df.copy()
    df.loc[50, "value"] = np.nan
    with pytest.raises(InvalidMethodInputError, match="manquantes internes"):
        run_garch(df, "date", "value")


def test_garch_rejects_non_datetime_time(garch_df: pd.DataFrame) -> None:
    df = garch_df.copy()
    df["date"] = df["date"].astype(str)
    with pytest.raises(InvalidMethodInputError, match="datetime"):
        run_garch(df, "date", "value")


def test_garch_rejects_irregular_frequency(garch_df: pd.DataFrame) -> None:
    df = garch_df.copy()
    df.loc[len(df) - 1, "date"] = df.loc[len(df) - 1, "date"] + pd.DateOffset(days=2)
    with pytest.raises(InvalidMethodInputError, match="Fréquence"):
        run_garch(df, "date", "value")


def test_garch_rejects_constant_series(garch_df: pd.DataFrame) -> None:
    df = garch_df.copy()
    df["value"] = 1.0
    with pytest.raises(InvalidMethodInputError, match="constante"):
        run_garch(df, "date", "value")


def test_garch_rejects_insufficient_sample_size() -> None:
    df = _make_garch_df(n=20)
    with pytest.raises(InvalidMethodInputError, match="Observations insuffisantes"):
        run_garch(df, "date", "value")


@pytest.mark.parametrize("p", [0, -1, 1.5, True, "1"])
def test_garch_rejects_invalid_p(garch_df: pd.DataFrame, p: object) -> None:
    with pytest.raises(InvalidMethodInputError, match="p"):
        run_garch(garch_df, "date", "value", p=p)  # type: ignore[arg-type]


@pytest.mark.parametrize("q", [-1, 1.5, True, "1"])
def test_garch_rejects_invalid_q(garch_df: pd.DataFrame, q: object) -> None:
    with pytest.raises(InvalidMethodInputError, match="q"):
        run_garch(garch_df, "date", "value", q=q)  # type: ignore[arg-type]


def test_garch_rejects_invalid_mean(garch_df: pd.DataFrame) -> None:
    with pytest.raises(InvalidMethodInputError, match="moyenne"):
        run_garch(garch_df, "date", "value", mean="invalid")


def test_garch_rejects_invalid_dist(garch_df: pd.DataFrame) -> None:
    with pytest.raises(InvalidMethodInputError, match="Distribution"):
        run_garch(garch_df, "date", "value", dist="cauchy")


def test_garch_rejects_missing_columns(garch_df: pd.DataFrame) -> None:
    with pytest.raises(InvalidMethodInputError, match="Variables manquantes"):
        run_garch(garch_df, "wrong", "value")


def test_garch_zero_mean(garch_df: pd.DataFrame) -> None:
    result = run_garch(garch_df, "date", "value", mean="Zero")
    assert "mu" not in result.estimates
    assert "omega" in result.estimates
    assert result.model_metrics["mean"] == "Zero"


def test_garch_student_t_distribution(garch_df: pd.DataFrame) -> None:
    result = run_garch(garch_df, "date", "value", dist="t")
    assert result.model_metrics["dist"] == "t"
    assert "nu" in result.estimates
    assert result.estimates["nu"] > 2.0


def test_garch_autocorrelated_residuals_trigger_diagnostic() -> None:
    # Série sinusoïdale : les résidus standardisés GARCH restent autocorrélés.
    n = 300
    t = np.arange(n, dtype=float)
    rng = np.random.default_rng(1)
    value = np.sin(2.0 * np.pi * t / 12.0) + 0.05 * rng.normal(size=n)
    df = pd.DataFrame(
        {"date": pd.date_range("2020-01-01", periods=n, freq="D"), "value": value}
    )
    result = run_garch(df, "date", "value", p=1, q=1)
    findings = [f for f in result.diagnostics if f.code == "AUTOCORRELATED_RESIDUALS"]
    assert findings
    assert all(f.severity == Severity.PROBABLE_ISSUE for f in findings)
    assert all(f.details["test"] == "ljung_box" for f in findings)


def test_garch_generated_code_compiles(garch_df: pd.DataFrame, garch_result) -> None:
    code = garch_result.generated_code
    assert "Modèle GARCH ajusté" in code
    assert "arch_model" in code
    assert "Ljung-Box" in code
    compile(code, "<garch>", "exec")


def test_codegen_registry_garch() -> None:
    code = generate_reproducible_code(
        "garch",
        {
            "time": "date",
            "value": "value",
            "p": 1,
            "q": 1,
            "mean": "Constant",
            "dist": "normal",
        },
    )
    compile(code, "<garch_registry>", "exec")
    assert "arch_model" in code
    assert "p=1" in code
    assert "q=1" in code
