"""Validation croisée des méthodes de survie contre R (Phase 21 T21.7).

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
from app.survival.aft import run_aft
from app.survival.competing import run_cumulative_incidence
from app.survival.cox import run_cox_ph
from app.survival.km import run_kaplan_meier, run_logrank_test
from app.survival.reliability import run_weibull_reliability

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = PROJECT_ROOT / "tests" / "benchmarks"
DATA_PATH = BENCHMARK_DIR / "data" / "survival_demo.csv"

METHOD_IDS = [
    "kaplan_meier",
    "logrank_test",
    "cox_ph",
    "aft_regression",
    "competing_risks",
    "weibull_reliability",
]


def _load_benchmark(method_id: str) -> dict[str, Any]:
    path = BENCHMARK_DIR / f"{method_id}.json"
    assert path.exists(), f"Référence R absente : {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def _assert_close(actual: float, expected: float, rtol: float, label: str) -> None:
    assert math.isclose(
        float(actual), float(expected), rel_tol=rtol, abs_tol=1e-14
    ), f"{label} : {actual!r} != {expected!r} (rtol={rtol})"


@pytest.fixture(scope="module")
def r_dataset() -> pd.DataFrame:
    """Jeu de données fixe partagé par les références R de la Phase 21."""
    return pd.read_csv(DATA_PATH)


# ============================================================================
# Intégrité du dispositif de références R
# ============================================================================


@pytest.mark.parametrize("method_id", METHOD_IDS)
def test_r_benchmark_schema_and_files(method_id: str) -> None:
    """Chaque référence respecte le schéma V2 §7.5 et est rejouable."""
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


# ============================================================================
# T21.1 — Kaplan-Meier et log-rank (tolérance rel=1e-6)
# ============================================================================


def test_kaplan_meier_matches_r(r_dataset: pd.DataFrame) -> None:
    """La table de survie et la médiane concordent avec survival::survfit."""
    reference = _load_benchmark("kaplan_meier")
    expected = reference["expected"]
    params = reference["params"]
    rtol = float(reference["rtol"])

    result = run_kaplan_meier(r_dataset, params["duration"], params["event"])
    table = pd.DataFrame(result.model_metrics["tables"]["survival_table"])
    times = table["time"].to_numpy(dtype=float)
    survival = table["survival_prob"].to_numpy(dtype=float)

    assert np.all(np.diff(times) >= -1e-12)
    assert np.all(np.diff(survival) <= 1e-12)

    matched_survival: list[float] = []
    for expected_time, _ in zip(expected["times"], expected["survival"]):
        index = int(np.argmin(np.abs(times - expected_time)))
        assert abs(times[index] - expected_time) <= 1e-9
        matched_survival.append(float(survival[index]))

    np.testing.assert_allclose(
        matched_survival,
        expected["survival"],
        rtol=rtol,
        atol=1e-12,
    )
    _assert_close(
        result.model_metrics["median_survival"],
        expected["median_survival"],
        rtol,
        "médiane de survie",
    )


def test_logrank_test_matches_r(r_dataset: pd.DataFrame) -> None:
    """La statistique et la p-value concordent avec survival::survdiff."""
    reference = _load_benchmark("logrank_test")
    expected = reference["expected"]
    params = reference["params"]
    rtol = float(reference["rtol"])

    result = run_logrank_test(
        r_dataset, params["duration"], params["event"], params["group"]
    )
    metrics = result.model_metrics
    _assert_close(
        metrics["test_statistic"], expected["test_statistic"], rtol, "chi2 log-rank"
    )
    _assert_close(metrics["p_value"], expected["p_value"], rtol, "p-value log-rank")


# ============================================================================
# T21.2 — Modèle de Cox (tolérance rel=1e-4)
# ============================================================================


def test_cox_ph_matches_r(r_dataset: pd.DataFrame) -> None:
    """Cox PH (HR, IC, log-vraisemblance, AIC) concorde avec survival::coxph."""
    reference = _load_benchmark("cox_ph")
    expected = reference["expected"]
    params = reference["params"]
    rtol = float(reference["rtol"])

    result = run_cox_ph(
        r_dataset,
        params["duration"],
        params["event"],
        list(params["predictors"]),
    )
    for variable in params["predictors"]:
        _assert_close(
            math.log(result.estimates[variable]),
            expected["coef"][variable],
            rtol,
            f"coef {variable}",
        )
        _assert_close(
            result.estimates[variable],
            expected["hr"][variable],
            rtol,
            f"HR {variable}",
        )
        _assert_close(
            result.standard_errors[variable],
            expected["se"][variable],
            rtol,
            f"SE {variable}",
        )
        _assert_close(
            result.confidence_intervals[variable][0],
            expected["ci_lower"][variable],
            rtol,
            f"borne basse IC {variable}",
        )
        _assert_close(
            result.confidence_intervals[variable][1],
            expected["ci_upper"][variable],
            rtol,
            f"borne haute IC {variable}",
        )
        _assert_close(
            result.p_values[variable],
            expected["p_value"][variable],
            rtol,
            f"p-value {variable}",
        )

    metrics = result.model_metrics
    _assert_close(
        metrics["concordance"], expected["concordance"], rtol, "concordance"
    )
    _assert_close(
        metrics["log_likelihood"], expected["log_likelihood"], rtol, "log-vraisemblance"
    )
    _assert_close(metrics["aic"], expected["aic"], rtol, "AIC")


# ============================================================================
# T21.3 — Modèles AFT paramétriques (tolérance rel=1e-4)
# ============================================================================


@pytest.mark.parametrize("distribution", ["weibull", "lognormal", "loglogistic"])
def test_aft_matches_r(r_dataset: pd.DataFrame, distribution: str) -> None:
    """Les trois distributions AFT concordent avec survival::survreg."""
    reference = _load_benchmark("aft_regression")
    expected = reference["expected"]["distributions"][distribution]
    params = reference["params"]
    rtol = float(reference["rtol"])

    result = run_aft(
        r_dataset,
        params["duration"],
        params["event"],
        list(params["predictors"]),
        distribution=distribution,
    )

    acceleration = {
        row["variable"]: row["coef"]
        for row in result.model_metrics["tables"]["acceleration_factors"]
    }
    for covariate, expected_coef in expected["coef"].items():
        _assert_close(
            acceleration[covariate],
            expected_coef,
            rtol,
            f"coef AFT {distribution} {covariate}",
        )

    ancillary_rows = result.model_metrics["tables"]["ancillary_parameters"]
    assert len(ancillary_rows) == 1
    ancillary_coef = float(ancillary_rows[0]["coef"])
    # Correspondance des paramétrisations lifelines / survreg :
    # weibull : rho = exp(beta_rho) et sigma = 1/rho ;
    # lognormal : sigma = exp(beta_sigma) ;
    # loglogistic : beta = exp(beta_param) et sigma = 1/beta.
    sign = 1.0 if distribution == "lognormal" else -1.0
    _assert_close(
        sign * ancillary_coef,
        expected["log_scale"],
        rtol,
        f"log(scale) AFT {distribution}",
    )

    metrics = result.model_metrics
    _assert_close(
        metrics["log_likelihood"],
        expected["log_likelihood"],
        rtol,
        f"log-vraisemblance AFT {distribution}",
    )
    _assert_close(
        metrics["aic"], expected["aic"], rtol, f"AIC AFT {distribution}"
    )


# ============================================================================
# T21.4 — Risques concurrents (cmprsk::cuminc)
# ============================================================================


def test_competing_risks_matches_r(r_dataset: pd.DataFrame) -> None:
    """L'incidence cumulative Aalen-Johansen concorde avec cmprsk::cuminc."""
    reference = _load_benchmark("competing_risks")
    expected = reference["expected"]
    params = reference["params"]
    rtol = float(reference["rtol"])

    result = run_cumulative_incidence(
        r_dataset,
        params["duration"],
        params["event_type"],
        params["event_of_interest"],
    )
    table = pd.DataFrame(
        result.model_metrics["tables"]["cumulative_incidence"]
    ).sort_values("time")
    times = table["time"].to_numpy(dtype=float)
    incidence = table["cumulative_incidence"].to_numpy(dtype=float)

    grid = np.asarray(expected["times"], dtype=float)
    indices = np.searchsorted(times, grid, side="right") - 1
    evaluated = np.where(indices >= 0, incidence[np.clip(indices, 0, None)], 0.0)

    np.testing.assert_allclose(
        evaluated,
        expected["cumulative_incidence"],
        rtol=rtol,
        atol=1e-12,
    )


# ============================================================================
# T21.5 — Fiabilité Weibull (survival::survreg)
# ============================================================================


def test_weibull_reliability_matches_r(r_dataset: pd.DataFrame) -> None:
    """Lambda, rho, MTTF, B10, B50 et courbe concordent avec survreg."""
    reference = _load_benchmark("weibull_reliability")
    expected = reference["expected"]
    params = reference["params"]
    rtol = float(reference["rtol"])

    result = run_weibull_reliability(
        r_dataset, params["duration"], params["event"]
    )
    metrics = result.model_metrics
    for key in ["lambda", "rho", "MTTF", "B10", "B50"]:
        _assert_close(metrics[key], expected[key], rtol, f"fiabilité {key}")

    curve_by_time = {
        int(row["time"]): row["reliability"]
        for row in metrics["tables"]["reliability_curve"]
    }
    for time_value, expected_reliability in zip(
        expected["reliability_times"], expected["reliability_curve"]
    ):
        _assert_close(
            curve_by_time[int(time_value)],
            expected_reliability,
            rtol,
            f"fiabilité R({time_value})",
        )
