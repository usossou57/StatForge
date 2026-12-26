"""Tests T32.3 — service d'analyses, RunSpec et archive."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from app.core.context import RuntimeContext
from app.diagnostics.models import DiagnosticFinding, Severity
from app.errors import InvalidMethodInputError, StorageError
from app.reports.publication import build_regression_table
from app.results.archive import result_from_archive
from app.results.models import AnalysisResult
from app.services.analyses import (
    RunSpec,
    compare_analyses,
    list_analyses,
    load_result,
    load_run_spec,
    run_analysis,
)
from app.services.projects import create_project
from app.statistics.registry import get_method


def _ctx(tmp_path: Path, user_id: str = "alice", mode: str = "desktop") -> RuntimeContext:
    return RuntimeContext(
        mode=mode,  # type: ignore[arg-type]
        user_id=user_id,
        data_root=tmp_path / "data",
    )


@pytest.fixture()
def sample_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 60
    dates = pd.date_range("2020-01-01", periods=n, freq="MS")
    return pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "y": rng.normal(size=n),
            "z": rng.normal(size=n),
            "g": np.where(np.arange(n) % 2 == 0, "a", "b"),
            "id": np.repeat(np.arange(12), 5),
            "time": rng.integers(1, 20, size=n),
            "event": rng.integers(0, 2, size=n),
            "date": dates,
        }
    )


def _direct_call(method_id: str, df: pd.DataFrame, params: dict[str, Any]) -> Any:
    _spec, func = get_method(method_id)
    return func(df=df, **params)


def _assert_nested_approx(actual: Any, expected: Any) -> None:
    if isinstance(expected, dict) and isinstance(actual, dict):
        assert set(actual) == set(expected)
        for key in expected:
            _assert_nested_approx(actual[key], expected[key])
        return
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        assert actual == pytest.approx(expected)
        return
    assert actual == expected


def test_run_analysis_matches_direct_registry_and_archives(tmp_path: Path, sample_df: pd.DataFrame) -> None:
    ctx = _ctx(tmp_path)
    project_id = create_project(ctx, "Analyse linéaire")
    params = {"outcome": "y", "predictors": ["x"]}

    analysis_id, result = run_analysis(
        ctx, project_id, sample_df, "linear_regression", params
    )
    direct = _direct_call("linear_regression", sample_df, params)

    assert len(analysis_id) == 32
    assert int(analysis_id, 16) >= 0
    assert result.method == direct.method
    assert result.sample_size == direct.sample_size
    _assert_nested_approx(result.estimates, direct.estimates)
    _assert_nested_approx(result.p_values, direct.p_values)
    _assert_nested_approx(result.standard_errors, direct.standard_errors)
    assert result.confidence_intervals == direct.confidence_intervals

    analyses_path = (
        tmp_path / "data" / "users" / "alice" / "projects" / project_id / "analyses"
    )
    result_path = analyses_path / f"{analysis_id}.json"
    runspec_path = analyses_path / f"{analysis_id}.run.json"
    assert result_path.is_file()
    assert runspec_path.is_file()
    assert stat.S_IMODE(analyses_path.stat().st_mode) == 0o700
    assert stat.S_IMODE(result_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(runspec_path.stat().st_mode) == 0o600

    archived = json.loads(result_path.read_text(encoding="utf-8"))
    # Format V1 inchangé : pas de schema_version ajouté au projet V1.
    assert "schema_version" not in archived
    assert archived["project_id"] == analysis_id
    assert archived["method"] == "linear_regression"
    assert load_result(ctx, project_id, analysis_id) == archived

    runspec_data = json.loads(runspec_path.read_text(encoding="utf-8"))
    assert runspec_data["schema_version"] == 1
    runspec = load_run_spec(ctx, project_id, analysis_id)
    assert isinstance(runspec, RunSpec)
    assert runspec.method_id == "linear_regression"
    assert runspec.params == params
    assert runspec.dataset_hash == hashlib.sha256(
        sample_df.to_csv(index=False).encode("utf-8")
    ).hexdigest()
    assert runspec.transform_log_json is None
    assert runspec.schema_version == 1

    listed = list_analyses(ctx, project_id)
    assert len(listed) == 1
    assert listed[0]["analysis_id"] == analysis_id
    assert listed[0]["method"] == "linear_regression"
    assert listed[0]["method_id"] == "linear_regression"
    assert listed[0]["has_run_spec"] is True


@pytest.mark.parametrize(
    ("method_id", "params"),
    [
        ("t_test", {"outcome": "y", "group": "g"}),
        ("linear_regression", {"outcome": "y", "predictors": ["x"]}),
        ("run_correlation", {"variables": ["x", "y"]}),
        ("detect_outliers", {"columns": ["x"]}),
        ("kaplan_meier", {"duration": "time", "event": "event", "group": "g"}),
        ("arima", {"time": "date", "value": "y", "order": [1, 0, 0]}),
        (
            "mixed_effects_regression",
            {"outcome": "y", "fixed": ["x"], "group": "id"},
        ),
        (
            "gee_regression",
            {
                "outcome": "y",
                "predictors": ["x"],
                "group_var": "id",
                "family": "gaussian",
            },
        ),
    ],
)
def test_one_method_per_available_family(
    tmp_path: Path,
    sample_df: pd.DataFrame,
    method_id: str,
    params: dict[str, Any],
) -> None:
    ctx = _ctx(tmp_path)
    project_id = create_project(ctx, f"Famille {method_id}")
    analysis_id, result = run_analysis(ctx, project_id, sample_df, method_id, params)
    direct = _direct_call(method_id, sample_df, params)

    assert result.method == direct.method
    assert result.sample_size == direct.sample_size
    _assert_nested_approx(result.estimates, direct.estimates)
    _assert_nested_approx(result.p_values, direct.p_values)

    archived = load_result(ctx, project_id, analysis_id)
    restored = result_from_archive(archived)
    assert restored.method == result.method
    assert restored.sample_size == result.sample_size
    _assert_nested_approx(restored.estimates, result.estimates)

    spec = get_method(method_id)[0]
    assert spec.family
    runspec = load_run_spec(ctx, project_id, analysis_id)
    assert runspec is not None
    assert runspec.method_id == method_id


def test_params_validated_against_method_signature(tmp_path: Path, sample_df: pd.DataFrame) -> None:
    ctx = _ctx(tmp_path)
    project_id = create_project(ctx, "Validation")

    with pytest.raises(InvalidMethodInputError):
        run_analysis(ctx, project_id, sample_df, "linear_regression", {"outcome": "y", "predictors": ["x"], "inconnu": 1})
    with pytest.raises(InvalidMethodInputError):
        run_analysis(ctx, project_id, sample_df, "linear_regression", {"outcome": "y"})
    with pytest.raises(InvalidMethodInputError):
        run_analysis(ctx, project_id, sample_df, "linear_regression", {"outcome": "y", "predictors": ["x"], "df": sample_df})
    with pytest.raises(InvalidMethodInputError):
        run_analysis(ctx, project_id, sample_df, "methode_inexistante", {})
    with pytest.raises(InvalidMethodInputError):
        run_analysis(ctx, project_id, sample_df, "linear_regression", "pas un dict")  # type: ignore[arg-type]
    with pytest.raises(InvalidMethodInputError):
        run_analysis(
            ctx,
            project_id,
            sample_df,
            "linear_regression",
            {"outcome": "y", "predictors": object()},
        )
    with pytest.raises(InvalidMethodInputError):
        run_analysis(ctx, project_id, "pas un df", "linear_regression", {"outcome": "y", "predictors": ["x"]})  # type: ignore[arg-type]

    assert list_analyses(ctx, project_id) == []


def test_result_from_archive_roundtrip_and_v1_compat(tmp_path: Path) -> None:
    original = AnalysisResult(
        method="linear_regression",
        dataset_id="dataset_001",
        variables={
            "y": {"role": "outcome", "name": "y"},
            "x": {"role": "predictor", "name": "x"},
        },
        sample_size=20,
        preprocessing=["Ajout d'une constante"],
        estimates={"const": 0.5, "x": 1.0},
        standard_errors={"const": 0.1, "x": 0.2},
        confidence_intervals={"const": (0.3, 0.7), "x": (0.6, 1.4)},
        p_values={"const": 0.001, "x": 0.002},
        model_metrics={"r_squared": 0.9, "n_obs": 20},
        diagnostics=[
            DiagnosticFinding(
                code="HIGH_VIF",
                severity=Severity.WARNING,
                message="Avertissement de test",
                details={"variable": "x", "vif": 6.2},
            )
        ],
        warnings=["warning"],
        assumptions_checked=["linéarité"],
        generated_code="print('ok')",
        execution_log=["log"],
        software_versions={"python": "3.11"},
        created_at=datetime(2026, 1, 1, 12, 0, tzinfo=UTC),
        project_id="proj_001",
    )
    archive = json.loads(original.to_json())
    restored = result_from_archive(archive)
    assert isinstance(restored, AnalysisResult)
    assert json.loads(restored.to_json()) == archive
    table = build_regression_table([restored])
    assert table.rows

    fixture = json.loads(
        Path("tests/compat/fixtures/project_v2_demo.json").read_text(encoding="utf-8")
    )
    legacy = result_from_archive(fixture)
    assert legacy.method == "linear_regression"
    assert legacy.sample_size == 20
    assert legacy.estimates["x"] == 1.0
    assert legacy.project_id == "compat_demo_lr"

    with pytest.raises(InvalidMethodInputError):
        result_from_archive({})
    with pytest.raises(InvalidMethodInputError):
        result_from_archive("pas un dict")  # type: ignore[arg-type]


def test_legacy_analysis_without_runspec_remains_readable(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    project_id = create_project(ctx, "Anciennes analyses")
    analyses_path = (
        tmp_path / "data" / "users" / "alice" / "projects" / project_id / "analyses"
    )
    analyses_path.mkdir(mode=0o700)
    fixture = Path("tests/compat/fixtures/project_v2_demo.json")
    shutil.copyfile(fixture, analyses_path / "compat_demo_lr.json")

    assert load_result(ctx, project_id, "compat_demo_lr")["project_id"] == "compat_demo_lr"
    assert load_run_spec(ctx, project_id, "compat_demo_lr") is None
    listed = list_analyses(ctx, project_id)
    assert [item["analysis_id"] for item in listed] == ["compat_demo_lr"]
    assert listed[0]["has_run_spec"] is False
    assert listed[0]["method_id"] is None

    restored = result_from_archive(load_result(ctx, project_id, "compat_demo_lr"))
    assert restored.method == "linear_regression"


def test_compare_analyses_and_guards(tmp_path: Path, sample_df: pd.DataFrame) -> None:
    ctx = _ctx(tmp_path)
    project_id = create_project(ctx, "Comparaison")

    id_x, _ = run_analysis(
        ctx,
        project_id,
        sample_df,
        "linear_regression",
        {"outcome": "y", "predictors": ["x"]},
    )
    id_x2, _ = run_analysis(
        ctx,
        project_id,
        sample_df,
        "linear_regression",
        {"outcome": "y", "predictors": ["x2"]},
    )
    comparison = compare_analyses(ctx, project_id, [id_x, id_x2])
    assert comparison["family"] == "linear_regression"
    assert comparison["n_models"] == 2
    assert len(comparison["comparison_table"]) == 2
    assert sum(1 for row in comparison["comparison_table"] if row["is_best"]) == 1

    id_t, _ = run_analysis(
        ctx, project_id, sample_df, "t_test", {"outcome": "y", "group": "g"}
    )
    with pytest.raises(InvalidMethodInputError):
        compare_analyses(ctx, project_id, [id_x, id_t])

    id_t_z, _ = run_analysis(
        ctx, project_id, sample_df, "t_test", {"outcome": "z", "group": "g"}
    )
    with pytest.raises(InvalidMethodInputError):
        compare_analyses(ctx, project_id, [id_t, id_t_z])

    id_z, _ = run_analysis(
        ctx,
        project_id,
        sample_df,
        "linear_regression",
        {"outcome": "z", "predictors": ["x"]},
    )
    with pytest.raises(InvalidMethodInputError):
        compare_analyses(ctx, project_id, [id_x, id_z])

    smaller = sample_df.iloc[:-5].copy()
    id_small, _ = run_analysis(
        ctx,
        project_id,
        smaller,
        "linear_regression",
        {"outcome": "y", "predictors": ["x"]},
    )
    with pytest.raises(InvalidMethodInputError):
        compare_analyses(ctx, project_id, [id_x, id_small])
    with pytest.raises(InvalidMethodInputError):
        compare_analyses(ctx, project_id, [id_x])
    with pytest.raises(StorageError):
        load_result(ctx, project_id, "analyse_absente")
    with pytest.raises(StorageError):
        load_result(ctx, project_id, "..")
    assert not os.path.exists(tmp_path / "hors_racine")


def test_analyses_are_isolated_between_users(tmp_path: Path, sample_df: pd.DataFrame) -> None:
    alice = _ctx(tmp_path, "alice")
    bob = _ctx(tmp_path, "bob")
    alice_project = create_project(alice, "Alice")
    analysis_id, _ = run_analysis(
        alice,
        alice_project,
        sample_df,
        "linear_regression",
        {"outcome": "y", "predictors": ["x"]},
    )

    bob_project = create_project(bob, "Bob")
    assert list_analyses(bob, bob_project) == []
    with pytest.raises(StorageError):
        load_result(bob, bob_project, analysis_id)
    with pytest.raises(StorageError):
        load_result(bob, alice_project, analysis_id)
    assert load_result(alice, alice_project, analysis_id)["method"] == "linear_regression"
