"""T34.3 — analyses du projet (rattachement, obsolescence)."""

from __future__ import annotations

import json

import pandas as pd

from app.academic.store import load_academic_project
from app.core.context import RuntimeContext
from app.core.storage import StoragePaths
from app.services.analyses import run_analysis
from app.services.projects import (
    attach_analysis,
    detach_analysis,
    get_analysis_obsolescence_status,
    list_project_analysis_links,
    update_analysis_link,
)
from app.services.projects import create_project


def _ctx(tmp_path):
    return RuntimeContext(mode="desktop", user_id="local", data_root=tmp_path)


def _write_fake_analysis(ctx: RuntimeContext, project_id: str, analysis_id: str, runspec: dict | None) -> None:
    paths = StoragePaths(ctx)
    with paths.open_project(project_id) as project_dir, project_dir.open_dir("analyses", create=True) as analyses_dir:
        analyses_dir.write_atomic(f"{analysis_id}.json", b"{}")
        if runspec is not None:
            analyses_dir.write_atomic(
                f"{analysis_id}.run.json",
                json.dumps(runspec, ensure_ascii=False).encode("utf-8"),
            )


def test_attach_title_order_exclude(tmp_path) -> None:
    ctx = _ctx(tmp_path)
    project_id = create_project(ctx, "Demo")
    _write_fake_analysis(ctx, project_id, "a1", None)
    _write_fake_analysis(ctx, project_id, "a2", None)

    attach_analysis(ctx, project_id, "a1", title="Première")
    attach_analysis(ctx, project_id, "a2", title="Deuxième")
    links = list_project_analysis_links(ctx, project_id)
    assert [l["analysis_id"] for l in links] == ["a1", "a2"]
    assert links[0]["title"] == "Première"
    assert links[0]["order"] == 0
    assert links[1]["order"] == 1

    update_analysis_link(ctx, project_id, "a2", title="Renommée", order=0, included_in_report=False)
    update_analysis_link(ctx, project_id, "a1", order=1)
    links = list_project_analysis_links(ctx, project_id)
    assert [l["analysis_id"] for l in links] == ["a2", "a1"]
    assert links[0]["title"] == "Renommée"
    assert links[0]["included_in_report"] is False

    detach_analysis(ctx, project_id, "a2")
    links = list_project_analysis_links(ctx, project_id)
    assert [l["analysis_id"] for l in links] == ["a1"]

    academic = load_academic_project(ctx, project_id)
    assert academic is not None
    assert [a.analysis_id for a in academic.analyses] == ["a1"]


def test_obsolescence_unknown_without_runspec(tmp_path) -> None:
    ctx = _ctx(tmp_path)
    project_id = create_project(ctx, "Demo")
    _write_fake_analysis(ctx, project_id, "a1", None)
    status = get_analysis_obsolescence_status(ctx, project_id, "a1")
    assert status["status"] == "unknown"
    assert status["reason"] == "runspec_missing"


def test_obsolescence_stale_when_transform_log_differs(tmp_path) -> None:
    ctx = _ctx(tmp_path)
    project_id = create_project(ctx, "Demo")
    runspec = {
        "schema_version": 1,
        "method_id": "correlation",
        "params": {},
        "dataset_hash": "hash1",
        "transform_log_json": json.dumps({"ops": ["log"]}),
    }
    _write_fake_analysis(ctx, project_id, "a1", runspec)

    status = get_analysis_obsolescence_status(
        ctx,
        project_id,
        "a1",
        current_dataset_hash="hash1",
        current_transform_log_json=json.dumps({"ops": ["log", "filter"]}),
    )
    assert status["status"] == "stale"
    assert "transform_log_mismatch" in (status["reason"] or "")


def test_obsolescence_stale_when_dataset_hash_differs(tmp_path) -> None:
    ctx = _ctx(tmp_path)
    project_id = create_project(ctx, "Demo")
    runspec = {
        "schema_version": 1,
        "method_id": "correlation",
        "params": {},
        "dataset_hash": "hash1",
        "transform_log_json": None,
    }
    _write_fake_analysis(ctx, project_id, "a1", runspec)
    status = get_analysis_obsolescence_status(
        ctx, project_id, "a1", current_dataset_hash="hash2"
    )
    assert status["status"] == "stale"
    assert status["reason"] == "dataset_hash_mismatch"


def test_real_run_then_transformation_marks_stale(tmp_path) -> None:
    ctx = _ctx(tmp_path)
    project_id = create_project(ctx, "Demo")
    df = pd.DataFrame({"x": [1, 2, 3, 4, 5, 6], "y": [2, 4, 6, 8, 10, 12]})
    analysis_id, _ = run_analysis(
        ctx,
        project_id,
        df,
        "run_correlation",
        {"variables": ["x", "y"], "method": "pearson"},
    )
    attach_analysis(ctx, project_id, analysis_id, title="Corr")

    # No current transform/hash provided => cannot prove staleness
    links = list_project_analysis_links(ctx, project_id)
    assert links[0]["status"] == "current"

    # Simule une transformation après analyse (log de transformation changé)
    links = list_project_analysis_links(
        ctx,
        project_id,
        current_transform_log_json=json.dumps({"ops": ["log(x)"]}),
    )
    assert links[0]["status"] == "stale"
    assert "transform_log_mismatch" in (links[0]["status_reason"] or "")
