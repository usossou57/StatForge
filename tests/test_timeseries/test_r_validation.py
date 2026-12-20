"""Validation croisée des méthodes de séries temporelles contre R (Phase 22 T22.1).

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
from app.timeseries.decomposition import run_holt_winters, run_stl_decomposition

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = PROJECT_ROOT / "tests" / "benchmarks"
DATA_PATH = BENCHMARK_DIR / "data" / "timeseries_demo.csv"

METHOD_IDS = ["stl_decomposition", "holt_winters"]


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
