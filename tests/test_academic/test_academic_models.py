"""T34.1 — modèles et persistance academic.json."""

from __future__ import annotations


import pytest

from app.academic.models import (
    AcademicProject,
    AnalysisLink,
    Hypothesis,
    Interpretation,
    ResearchObjective,
)
from app.academic.store import load_academic_project, save_academic_project
from app.core.context import RuntimeContext
from app.errors import SchemaVersionError, StorageError
from app.services.projects import create_project, open_project


def _ctx(tmp_path):
    return RuntimeContext(mode="desktop", user_id="local", data_root=tmp_path)


def _sample_project(project_id: str = "p1") -> AcademicProject:
    return AcademicProject(
        project_id=project_id,
        title="Étude",
        document_type="article",
        objectives=[ResearchObjective("o1", "Obj général", "general")],
        hypotheses=[Hypothesis("h1", "H1", objective_id="o1")],
        analyses=[AnalysisLink("a1", objective_ids=["o1"], hypothesis_ids=["h1"])],
        interpretations=[
            Interpretation("i1", "a1", "observed", "Observation", "user", True)
        ],
        allow_remote_ai=False,
        privacy_level="metadata_only",
    )


def test_academic_project_json_roundtrip() -> None:
    project = _sample_project()
    restored = AcademicProject.from_json(project.to_json())
    assert restored.project_id == project.project_id
    assert restored.document_type == "article"
    assert restored.objectives[0].objective_id == "o1"
    assert restored.hypotheses[0].user_assessment == "not_assessed"
    assert restored.interpretations[0].validated_by_user is True
    assert restored.allow_remote_ai is False
    assert restored.privacy_level == "metadata_only"


def test_academic_project_unknown_schema_version_rejected() -> None:
    project = _sample_project().to_dict()
    project["schema_version"] = 999
    with pytest.raises(SchemaVersionError):
        AcademicProject.from_dict(project)


def test_academic_project_orphan_link_rejected() -> None:
    project = _sample_project().to_dict()
    project["analyses"][0]["objective_ids"] = ["missing"]
    with pytest.raises(StorageError, match="Lien orphelin"):
        AcademicProject.from_dict(project)


def test_academic_project_orphan_interpretation_rejected() -> None:
    project = _sample_project().to_dict()
    project["interpretations"][0]["analysis_id"] = "missing_analysis"
    with pytest.raises(StorageError, match="Lien orphelin"):
        AcademicProject.from_dict(project)


def test_academic_store_roundtrip(tmp_path) -> None:
    ctx = _ctx(tmp_path)
    project_id = create_project(ctx, "Demo")
    project = _sample_project(project_id=project_id)
    save_academic_project(ctx, project)
    loaded = load_academic_project(ctx, project_id)
    assert loaded is not None
    assert loaded.project_id == project_id
    assert loaded.title == "Étude"
    assert loaded.privacy_level == "metadata_only"


def test_project_without_academic_json_opens_normally(tmp_path) -> None:
    ctx = _ctx(tmp_path)
    project_id = create_project(ctx, "V1")
    # Simule un projet legacy V1/V2 sans academic.json.
    from app.core.storage import StoragePaths

    paths = StoragePaths(ctx)
    with paths.open_project(project_id) as project_dir:
        # remove academic.json if created by create_project
        import os
        try:
            os.unlink("academic.json", dir_fd=project_dir._ensure_open())
        except FileNotFoundError:
            pass
    meta = open_project(ctx, project_id)
    assert meta["project_id"] == project_id
    assert load_academic_project(ctx, project_id) is None


def test_corrupted_academic_json_is_reported_clearly(tmp_path) -> None:
    ctx = _ctx(tmp_path)
    project_id = create_project(ctx, "Demo")
    # Corrupt academic.json directly in storage
    from app.core.storage import StoragePaths

    paths = StoragePaths(ctx)
    with paths.open_project(project_id) as project_dir:
        project_dir.write_atomic("academic.json", b"{not-json")
    with pytest.raises(StorageError, match="academic.json"):
        load_academic_project(ctx, project_id)
    # Project metadata still opens (does not block analyses/data)
    meta = open_project(ctx, project_id)
    assert meta["project_id"] == project_id
