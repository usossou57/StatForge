"""Intégration de la Phase 22 (T22.1) : registre, outils et codegen."""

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
from app.timeseries.decomposition import run_holt_winters, run_stl_decomposition

TIMESERIES_METHOD_IDS = {"stl_decomposition", "holt_winters"}
TIMESERIES_TOOL_NAMES = {"run_stl_decomposition", "run_holt_winters"}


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


@pytest.fixture(scope="module")
def ts_df() -> pd.DataFrame:
    return _make_series_df()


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
    }
    for method_id, params in params_by_method.items():
        code = generate_reproducible_code(method_id, params)
        assert isinstance(code, str) and code.strip()
        compile(code, f"<{method_id}>", "exec")


def test_timeseries_tools_exposed_and_dispatched(ts_df: pd.DataFrame) -> None:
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


@pytest.mark.parametrize("case_id", ["stl_decomposition", "holt_winters"])
def test_generated_timeseries_code_runs_standalone(
    ts_df: pd.DataFrame, case_id: str
) -> None:
    if case_id == "stl_decomposition":
        result = run_stl_decomposition(ts_df, "date", "value", 12)
    else:
        result = run_holt_winters(ts_df, "date", "value", 12, "add", "add")
    code = result.generated_code
    assert code.strip()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        ts_df.to_csv(tmp / "donnees.csv", index=False)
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
    assert "trend" in completed.stdout
