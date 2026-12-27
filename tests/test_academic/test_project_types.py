"""T34.2 — types de projets."""

from __future__ import annotations

from app.academic.templates import PROJECT_TYPE_TEMPLATES, get_project_type_template, list_project_types
from app.academic.models import ALLOWED_DOCUMENT_TYPES
from app.academic.store import load_academic_project
from app.core.context import RuntimeContext
from app.services.projects import create_project


def _ctx(tmp_path):
    return RuntimeContext(mode="desktop", user_id="local", data_root=tmp_path)


def test_all_six_document_types_have_templates() -> None:
    assert set(PROJECT_TYPE_TEMPLATES.keys()) == ALLOWED_DOCUMENT_TYPES
    assert len(list_project_types()) == 6


def test_analysis_has_no_required_academic_fields() -> None:
    t = get_project_type_template("analysis")
    assert t.suggested_fields == ()


def test_each_template_has_label_and_suggestions() -> None:
    for t in list_project_types():
        assert t.label_fr
        assert t.description_fr
        assert isinstance(t.suggested_fields, tuple)


def test_create_project_persists_document_type(tmp_path) -> None:
    ctx = _ctx(tmp_path)
    project_id = create_project(ctx, "Mon memoire", document_type="master_thesis")
    academic = load_academic_project(ctx, project_id)
    assert academic is not None
    assert academic.document_type == "master_thesis"
    assert academic.title == "Mon memoire"


def test_create_project_default_is_analysis(tmp_path) -> None:
    ctx = _ctx(tmp_path)
    project_id = create_project(ctx, "Simple")
    academic = load_academic_project(ctx, project_id)
    assert academic is not None
    assert academic.document_type == "analysis"
