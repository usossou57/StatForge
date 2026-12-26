"""T33.5 — recherche de méthodes (service)."""

from __future__ import annotations

from app.core.context import RuntimeContext
from app.services.analyses import search_methods_catalog
from app.data.models import DataDictionary, Variable


def _ctx(tmp_path):
    return RuntimeContext(mode="desktop", user_id="local", data_root=tmp_path)


def test_search_is_accent_insensitive(tmp_path) -> None:
    items = search_methods_catalog(_ctx(tmp_path), query="regression lineaire")
    ids = [i["method_id"] for i in items]
    assert "linear_regression" in ids


def test_search_filters_by_family(tmp_path) -> None:
    items = search_methods_catalog(_ctx(tmp_path), family="regression")
    assert items
    assert all(i["family"] == "regression" for i in items)


def test_search_marks_compatibility_with_catalog(tmp_path) -> None:
    dd = DataDictionary(
        dataset_name="d",
        n_rows=50,
        n_columns=2,
        variables={
            "y": Variable(name="y", dtype="numeric", semantic_type="continuous"),
            "x": Variable(name="x", dtype="numeric", semantic_type="continuous"),
        },
        source_path="test.csv",
        file_hash="abc123",
    )
    items = search_methods_catalog(_ctx(tmp_path), query="correlation", data_dictionary=dd)
    assert items
    assert all("compatible" in i for i in items)


def test_unavailable_extra_has_install_command(tmp_path, monkeypatch) -> None:
    # Force an extra to look unavailable
    import app.services.analyses as mod

    monkeypatch.setattr(mod, "_extra_installed", lambda extra: False if extra == "survival" else True)
    items = search_methods_catalog(_ctx(tmp_path), query="cox")
    cox = [i for i in items if i["method_id"] == "cox_ph"]
    if cox:
        assert cox[0]["available"] is False
        assert cox[0]["install_command"] == "uv sync --extra survival"
