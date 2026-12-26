"""Tests T32.2 — services projets et données."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path

import pytest

from app.core.context import RuntimeContext
from app.data.transform_log import TransformLog
from app.errors import InvalidMethodInputError, StorageError
from app.services.data import (
    apply_transform,
    get_dataset,
    get_transform_log,
    import_dataset,
    list_datasets,
    load_dataset,
)
from app.services.projects import (
    create_project,
    delete_project,
    list_projects,
    open_project,
)


def _ctx(tmp_path: Path, user_id: str = "alice", mode: str = "desktop") -> RuntimeContext:
    return RuntimeContext(
        mode=mode,  # type: ignore[arg-type]
        user_id=user_id,
        data_root=tmp_path / "data",
    )


def _write_csv(tmp_path: Path) -> Path:
    csv_path = tmp_path / "source.csv"
    csv_path.write_text(
        "x,y,groupe\n1,10,a\n2,20,b\n3,30,a\n4,40,b\n",
        encoding="utf-8",
    )
    return csv_path


def test_project_lifecycle_requires_explicit_confirmation(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    assert list_projects(ctx) == []

    project_id = create_project(ctx, "  Mon étude  ", "Description")
    assert len(project_id) == 32
    assert int(project_id, 16) >= 0

    project_json = (
        tmp_path / "data" / "users" / "alice" / "projects" / project_id / "project.json"
    )
    assert stat.S_IMODE(project_json.stat().st_mode) == 0o600
    assert stat.S_IMODE(project_json.parent.stat().st_mode) == 0o700
    stored = json.loads(project_json.read_text(encoding="utf-8"))
    assert stored["schema_version"] == 1
    assert stored["name"] == "Mon étude"

    listed = list_projects(ctx)
    assert [item["project_id"] for item in listed] == [project_id]
    assert open_project(ctx, project_id)["description"] == "Description"

    with pytest.raises(InvalidMethodInputError):
        delete_project(ctx, project_id)
    with pytest.raises(InvalidMethodInputError):
        delete_project(ctx, project_id, confirm=False)
    assert open_project(ctx, project_id)["project_id"] == project_id

    delete_project(ctx, project_id, confirm=True)
    assert list_projects(ctx) == []
    with pytest.raises(StorageError):
        open_project(ctx, project_id)


@pytest.mark.parametrize("bad_name", ["", "   ", "a\x00b", "a\nb", "x" * 201])
def test_create_project_rejects_invalid_name(tmp_path: Path, bad_name: str) -> None:
    ctx = _ctx(tmp_path)
    with pytest.raises(InvalidMethodInputError):
        create_project(ctx, bad_name)


def test_project_users_are_isolated(tmp_path: Path) -> None:
    alice = _ctx(tmp_path, "alice")
    bob = _ctx(tmp_path, "bob")
    project_id = create_project(alice, "Projet privé")

    assert [p["project_id"] for p in list_projects(alice)] == [project_id]
    assert list_projects(bob) == []
    with pytest.raises(StorageError):
        open_project(bob, project_id)
    with pytest.raises(StorageError):
        delete_project(bob, project_id, confirm=True)
    assert open_project(alice, project_id)["name"] == "Projet privé"


def test_invalid_project_id_rejected(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    for bad_id in ["", "..", "a" * 31, "z" * 32, "a" * 31 + "/"]:
        with pytest.raises(StorageError):
            open_project(ctx, bad_id)
        with pytest.raises(StorageError):
            delete_project(ctx, bad_id, confirm=True)


def test_import_dataset_copies_source_and_fingerprints(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    project_id = create_project(ctx, "Données")
    csv_path = _write_csv(tmp_path)

    metadata = import_dataset(ctx, project_id, csv_path, name="Échantillon")
    dataset_id = metadata["dataset_id"]
    assert len(dataset_id) == 32
    assert metadata["schema_version"] == 1
    assert metadata["name"] == "Échantillon"
    assert metadata["rows"] == 4
    assert metadata["columns"] == 3
    assert metadata["source_sha256"] == hashlib.sha256(csv_path.read_bytes()).hexdigest()
    assert metadata["sha256"] == hashlib.sha256(
        (tmp_path / "data" / "users" / "alice" / "projects" / project_id / "datasets" / dataset_id / "data.csv").read_bytes()
    ).hexdigest()

    dataset_path = (
        tmp_path
        / "data"
        / "users"
        / "alice"
        / "projects"
        / project_id
        / "datasets"
        / dataset_id
    )
    assert (dataset_path / "source.csv").read_bytes() == csv_path.read_bytes()
    assert (dataset_path / "metadata.json").is_file()
    assert stat.S_IMODE((dataset_path / "data.csv").stat().st_mode) == 0o600
    assert stat.S_IMODE((dataset_path / "metadata.json").stat().st_mode) == 0o600

    listed = list_datasets(ctx, project_id)
    assert [item["dataset_id"] for item in listed] == [dataset_id]
    assert get_dataset(ctx, project_id, dataset_id)["sha256"] == metadata["sha256"]

    df = load_dataset(ctx, project_id, dataset_id)
    assert list(df.columns) == ["x", "y", "groupe"]
    assert df["x"].tolist() == [1, 2, 3, 4]

    log = get_transform_log(ctx, project_id, dataset_id)
    assert isinstance(log, TransformLog)
    assert log.steps == []


def test_apply_transform_persists_data_and_transform_log(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    project_id = create_project(ctx, "Transformations")
    metadata = import_dataset(ctx, project_id, _write_csv(tmp_path))
    dataset_id = metadata["dataset_id"]
    source_sha = metadata["source_sha256"]
    initial_hash = metadata["sha256"]

    transformed, step = apply_transform(
        ctx, project_id, dataset_id, "standardize", {"columns": ["x"]}
    )
    assert step.operation == "standardize"
    assert abs(float(transformed["x"].mean())) < 1e-12
    assert len(transformed) == 4

    updated = get_dataset(ctx, project_id, dataset_id)
    assert updated["sha256"] != initial_hash
    assert updated["source_sha256"] == source_sha
    assert updated["rows"] == 4
    assert updated["columns"] == 3

    reloaded = load_dataset(ctx, project_id, dataset_id)
    assert reloaded["x"].tolist() == pytest.approx(transformed["x"].tolist())

    log = get_transform_log(ctx, project_id, dataset_id)
    assert len(log.steps) == 1
    assert log.steps[0].operation == "standardize"
    assert log.steps[0].columns_in == ["x"]

    recoded, step2 = apply_transform(
        ctx,
        project_id,
        dataset_id,
        "recode_values",
        column="groupe",
        mapping={"a": "A", "b": "B"},
    )
    assert step2.operation == "recode"
    assert recoded["groupe"].tolist() == ["A", "B", "A", "B"]
    assert len(get_transform_log(ctx, project_id, dataset_id).steps) == 2

    on_disk_log = json.loads(
        (
            tmp_path
            / "data"
            / "users"
            / "alice"
            / "projects"
            / project_id
            / "datasets"
            / dataset_id
            / "transform_log.json"
        ).read_text(encoding="utf-8")
    )
    assert on_disk_log["schema_version"] == 1
    assert len(on_disk_log["steps"]) == 2


def test_transform_errors_leave_dataset_unchanged(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    project_id = create_project(ctx, "Erreurs")
    metadata = import_dataset(ctx, project_id, _write_csv(tmp_path))
    dataset_id = metadata["dataset_id"]
    before = load_dataset(ctx, project_id, dataset_id)

    with pytest.raises(InvalidMethodInputError):
        apply_transform(ctx, project_id, dataset_id, "inconnue", {})
    with pytest.raises(InvalidMethodInputError):
        apply_transform(ctx, project_id, dataset_id, "standardize", {"bad": 1})
    with pytest.raises(InvalidMethodInputError):
        apply_transform(
            ctx,
            project_id,
            dataset_id,
            "standardize",
            {"columns": ["x"]},
            extra=1,
        )
    with pytest.raises(StorageError):
        load_dataset(ctx, project_id, "0" * 32)
    with pytest.raises(InvalidMethodInputError):
        load_dataset(ctx, project_id, "pas-un-id")

    after = load_dataset(ctx, project_id, dataset_id)
    assert after.equals(before)
    assert get_transform_log(ctx, project_id, dataset_id).steps == []
    assert get_dataset(ctx, project_id, dataset_id)["sha256"] == metadata["sha256"]


def test_import_invalid_format_or_corrupt_file_cleans_up(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    project_id = create_project(ctx, "Import")
    bad_ext = tmp_path / "data.unknown"
    bad_ext.write_bytes(b"x")
    with pytest.raises(InvalidMethodInputError):
        import_dataset(ctx, project_id, bad_ext)
    assert list_datasets(ctx, project_id) == []

    corrupt = tmp_path / "corrupt.parquet"
    corrupt.write_bytes(b"not a parquet file")
    with pytest.raises(InvalidMethodInputError):
        import_dataset(ctx, project_id, corrupt)
    assert list_datasets(ctx, project_id) == []

    missing = tmp_path / "absent.csv"
    with pytest.raises(StorageError):
        import_dataset(ctx, project_id, missing)
    assert list_datasets(ctx, project_id) == []


def test_import_rejects_symlink_source_without_touching_witness(
    tmp_path: Path,
) -> None:
    ctx = _ctx(tmp_path)
    project_id = create_project(ctx, "Sécurité")
    witness = tmp_path / "witness.csv"
    witness.write_text("x\n1\n", encoding="utf-8")
    link = tmp_path / "lien.csv"
    os.symlink(witness, link)

    with pytest.raises(StorageError):
        import_dataset(ctx, project_id, link)
    assert witness.read_text(encoding="utf-8") == "x\n1\n"
    assert list_datasets(ctx, project_id) == []


def test_services_work_without_streamlit(tmp_path: Path) -> None:
    sources = [
        Path("app/services/projects.py").read_text(encoding="utf-8"),
        Path("app/services/data.py").read_text(encoding="utf-8"),
    ]
    assert all("streamlit" not in source for source in sources)

    # Un contexte recréé (comme un nouveau script) retrouve les projets.
    ctx = _ctx(tmp_path)
    project_id = create_project(ctx, "Sans Streamlit")
    fresh = _ctx(tmp_path)
    assert open_project(fresh, project_id)["name"] == "Sans Streamlit"
