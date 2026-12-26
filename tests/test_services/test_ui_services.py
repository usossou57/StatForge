"""Tests T32.4 — services utilisés par l'UI (import → analyse → export)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from app.core.context import RuntimeContext
from app.services import analyses as analyses_service
from app.services import data as data_service
from app.services import projects as projects_service
from app.services import reports as reports_service


def _ctx(tmp_path: Path) -> RuntimeContext:
    return RuntimeContext(
        mode="desktop",
        user_id="local",
        data_root=tmp_path / "data",
    )


def _csv_bytes() -> bytes:
    return b"x,y,groupe\n1,10,a\n2,20,b\n3,30,a\n4,40,b\n5,50,a\n6,60,b\n"


def test_import_overview_and_manual_edit_roundtrip(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    project_id = projects_service.create_project(ctx, "sample.csv")
    metadata = data_service.import_dataset_bytes(
        ctx, project_id, "sample.csv", _csv_bytes()
    )
    dataset_id = metadata["dataset_id"]

    overview = data_service.get_dataset_overview(ctx, project_id, dataset_id)
    assert overview["rows"] == 6
    assert overview["columns"] == 3
    assert overview["dataset_name"] == "sample.csv"
    assert [row["Nom"] for row in overview["variables_table"]] == [
        "x",
        "y",
        "groupe",
    ]
    assert overview["numeric_describe"] is not None
    assert overview["categorical_summaries"][0]["var"] == "groupe"

    df = data_service.load_dataset(ctx, project_id, dataset_id)
    assert df["x"].tolist() == [1, 2, 3, 4, 5, 6]

    edit_view = data_service.get_dataset_edit_view(ctx, project_id, dataset_id)
    assert edit_view["can_undo"] is False
    assert edit_view["can_redo"] is False

    modified = edit_view["df"].copy()
    modified.loc[0, "y"] = 999
    updated, step = data_service.apply_manual_edit(
        ctx, project_id, dataset_id, modified
    )
    assert step is not None
    assert updated.loc[0, "y"] == 999
    assert data_service.load_dataset(ctx, project_id, dataset_id).loc[0, "y"] == 999

    after_edit = data_service.get_dataset_edit_view(ctx, project_id, dataset_id)
    assert after_edit["can_undo"] is True
    assert after_edit["has_steps"] is True
    assert after_edit["log_rows"][0]["operation"] == "manual_edit"

    restored = data_service.undo_dataset_edit(ctx, project_id, dataset_id)
    assert restored is not None
    assert restored.loc[0, "y"] == 10
    after_undo = data_service.get_dataset_edit_view(ctx, project_id, dataset_id)
    assert after_undo["can_undo"] is False
    assert after_undo["can_redo"] is True

    redone = data_service.redo_dataset_edit(ctx, project_id, dataset_id)
    assert redone is not None
    assert redone.loc[0, "y"] == 999


def test_import_analysis_export_replay_history_scenario(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    project_id = projects_service.create_project(ctx, "sample.csv")
    metadata = data_service.import_dataset_bytes(
        ctx, project_id, "sample.csv", _csv_bytes()
    )
    dataset_id = metadata["dataset_id"]
    df = data_service.load_dataset(ctx, project_id, dataset_id)

    plan = SimpleNamespace(
        proposed_method="linear_regression",
        outcome_variable="y",
        predictor_variables=["x"],
        reference_category=None,
    )
    analysis_id, result = analyses_service.execute_analysis(
        ctx,
        project_id,
        df,
        plan,
        research_question="Effet de x sur y",
        dataset_name="sample.csv",
    )
    assert result.method == "linear_regression"
    assert len(analysis_id) == 32

    listed = analyses_service.list_all_analyses(ctx)
    assert len(listed) == 1
    entry = listed[0]
    assert entry["analysis_id"] == analysis_id
    assert entry["project_id"] == project_id
    assert entry["research_question"] == "Effet de x sur y"
    assert entry["dataset_name"] == "sample.csv"
    assert entry["replay_count"] == 0

    exported = analyses_service.export_analysis_json(ctx, project_id, analysis_id)
    assert '"method": "linear_regression"' in exported

    replayed = analyses_service.replay_analysis(ctx, project_id, analysis_id, df)
    assert replayed.estimates == result.estimates
    state = analyses_service.get_analysis_replay_state(
        ctx, project_id, analysis_id
    )
    assert state["replay_count"] == 1
    assert state["status"] == "replayed"

    history = analyses_service.get_analysis_history(ctx)
    assert history["stats"]["total_analyses"] == 1
    assert history["stats"]["total_replays"] == 1
    assert history["entries"][0]["replay_count"] == 1
    assert history["entries"][0]["status"] == "replayed"

    loaded = analyses_service.load_analysis_result(ctx, project_id, analysis_id)
    assert loaded.method == "linear_regression"
    assert loaded.estimates == result.estimates

    archived_id = analyses_service.archive_analysis_result(
        ctx,
        project_id,
        df,
        result,
        research_question="Résultat corrigé",
        dataset_name="sample.csv",
    )
    assert archived_id != analysis_id

    report_html: Any = reports_service.generate_report(ctx, result, "html")
    assert "linear_regression" in report_html

    # Le générateur Markdown V1 ne formate pas les métriques imbriquées
    # (ex. ``tables``) ; on valide le service avec des métriques scalaires.
    from dataclasses import replace

    scalar_result = replace(result, model_metrics={"r_squared": 0.99})
    report_md: Any = reports_service.generate_report(
        ctx, scalar_result, "markdown"
    )
    assert "# Rapport d'analyse" in report_md
    assert "linear_regression" in report_md

    plot_bytes = reports_service.generate_coefficient_plot(
        ctx, project_id, result
    )
    assert plot_bytes.startswith(b"\x89PNG")
    plot_path = (
        tmp_path
        / "data"
        / "users"
        / "local"
        / "projects"
        / project_id
        / "reports"
        / "plots"
        / f"coef_plot_{result.method}.png"
    )
    assert plot_path.is_file()
