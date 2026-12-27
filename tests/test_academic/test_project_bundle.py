"""T34.5 — export/import bundle projet."""

from __future__ import annotations

import io
import json
import stat
import zipfile

import pandas as pd
import pytest

from app.academic.store import load_academic_project, save_academic_project
from app.core.context import RuntimeContext
from app.errors import StorageError
from app.services.analyses import run_analysis, replay_analysis
from app.services.projects import (
    create_project,
    export_project_bundle,
    import_project_bundle,
    list_projects,
    open_project,
)


def _ctx(tmp_path):
    return RuntimeContext(mode="desktop", user_id="local", data_root=tmp_path)


def _make_project_with_analysis(tmp_path):
    ctx = _ctx(tmp_path)
    project_id = create_project(ctx, "Demo", description="desc", document_type="article")
    # set consent true to verify reset on import
    academic = load_academic_project(ctx, project_id)
    assert academic is not None
    academic.allow_remote_ai = True
    save_academic_project(ctx, academic)

    df = pd.DataFrame({"x": [1, 2, 3, 4, 5, 6], "y": [2, 4, 6, 8, 10, 12]})
    analysis_id, _ = run_analysis(ctx, project_id, df, "run_correlation", {"variables": ["x", "y"]})
    return ctx, project_id, analysis_id, df


def test_export_import_roundtrip_without_data(tmp_path) -> None:
    ctx, project_id, analysis_id, _df = _make_project_with_analysis(tmp_path)
    bundle = export_project_bundle(ctx, project_id, include_data=False)

    with zipfile.ZipFile(io.BytesIO(bundle)) as zf:
        names = set(zf.namelist())
        assert "statforge_bundle.json" in names
        assert "project.json" in names
        assert "academic.json" in names
        assert any(n.startswith("analyses/") and n.endswith(".json") for n in names)
        assert not any(n.startswith("datasets/") for n in names)

    new_id = import_project_bundle(ctx, bundle)
    assert new_id != project_id
    projects = list_projects(ctx)
    ids = [p["project_id"] for p in projects]
    assert new_id in ids
    meta = open_project(ctx, new_id)
    assert meta.get("imported") is True
    assert meta.get("imported_from") == project_id

    academic = load_academic_project(ctx, new_id)
    assert academic is not None
    assert academic.allow_remote_ai is False  # reset
    assert academic.project_id == new_id


def test_export_import_roundtrip_with_data(tmp_path) -> None:
    ctx = _ctx(tmp_path)
    project_id = create_project(ctx, "Demo")
    # create a fake dataset file
    from app.core.storage import StoragePaths

    paths = StoragePaths(ctx)
    with paths.open_project(project_id) as project_dir, project_dir.open_dir("datasets", create=True) as ds:
        ds.write_atomic("raw.csv", b"a,b\n1,2\n", 0o600)

    bundle = export_project_bundle(ctx, project_id, include_data=True)
    with zipfile.ZipFile(io.BytesIO(bundle)) as zf:
        names = set(zf.namelist())
        assert "datasets/raw.csv" in names

    new_id = import_project_bundle(ctx, bundle)
    # dataset copied
    paths = StoragePaths(ctx)
    with paths.open_project(new_id) as project_dir, project_dir.open_dir("datasets") as ds:
        with ds.open_read("raw.csv") as handle:
            assert handle.read() == b"a,b\n1,2\n"


def test_import_refuses_zip_slip(tmp_path) -> None:
    ctx = _ctx(tmp_path)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as zf:
        zf.writestr("statforge_bundle.json", json.dumps({"format":"statforge_project_bundle","schema_version":1,"files":[]}))
        zf.writestr("project.json", json.dumps({"project_id":"abc","name":"x","description":"","created_at":"2026-01-01T00:00:00+00:00"}))
        zf.writestr("../evil.txt", "boom")
    with pytest.raises(StorageError, match="chemin non sûr|Bundle refusé"):
        import_project_bundle(ctx, out.getvalue())


def test_import_refuses_symlink(tmp_path) -> None:
    ctx = _ctx(tmp_path)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as zf:
        manifest = {"format":"statforge_project_bundle","schema_version":1,"files":[{"path":"project.json","sha256":"","size":0}]}
        zf.writestr("statforge_bundle.json", json.dumps(manifest))
        info = zipfile.ZipInfo("project.json")
        info.create_system = 3  # unix
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, "target")
    with pytest.raises(StorageError, match="lien symbolique|chemin non sûr|Bundle"):
        import_project_bundle(ctx, out.getvalue())


def test_replay_refused_after_import(tmp_path) -> None:
    ctx, project_id, analysis_id, df = _make_project_with_analysis(tmp_path)
    bundle = export_project_bundle(ctx, project_id, include_data=False)
    new_id = import_project_bundle(ctx, bundle)
    # find the copied analysis id (same name)
    from app.services.analyses import list_analyses
    analyses = list_analyses(ctx, new_id)
    assert analyses
    new_analysis_id = analyses[0]["analysis_id"]
    with pytest.raises(Exception, match="rejeu.*refusé|importé"):
        replay_analysis(ctx, new_id, new_analysis_id, df)
