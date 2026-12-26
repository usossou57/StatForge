"""Tests T32.1 — contexte, stockage confiné et lecture versionnée."""

from __future__ import annotations

import json
import os
import stat
import threading
from pathlib import Path

import pytest

from app.core.context import RuntimeContext
from app.core.io import read_versioned_json
from app.core.storage import StoragePaths
from app.errors import SchemaVersionError, StorageError

PROJECT_ID = "a1b2c3d4e5f60718293a4b5c6d7e8f90"


def _paths(tmp_path: Path, mode: str = "desktop") -> StoragePaths:
    ctx = RuntimeContext(
        mode=mode,  # type: ignore[arg-type]
        user_id="local",
        data_root=tmp_path / "data",
    )
    return StoragePaths(ctx)


def _create_project(paths: StoragePaths, project_id: str = PROJECT_ID) -> None:
    with (
        paths.open_user() as user,
        user.open_dir("projects", create=True) as projects,
        projects.open_dir(project_id, create=True),
    ):
        pass


def test_open_user_permissions_and_atomic_roundtrip(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    with paths.open_user() as user:
        assert stat.S_IMODE(paths.user_dir().stat().st_mode) == 0o700
        with user.open_dir("projects", create=True) as projects:
            assert stat.S_IMODE((paths.user_dir() / "projects").stat().st_mode) == 0o700
            with projects.open_dir(PROJECT_ID, create=True) as project:
                project.write_atomic("data.bin", b"contenu")
                file_path = paths.project_dir(PROJECT_ID) / "data.bin"
                assert stat.S_IMODE(file_path.stat().st_mode) == 0o600
                assert project.listdir() == ["data.bin"]
                with project.open_read("data.bin") as handle:
                    assert handle.read() == b"contenu"
                project.remove_file("data.bin")
                assert project.listdir() == []


def test_project_dir_and_verify_tree_clean(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    _create_project(paths)
    with paths.open_project(PROJECT_ID) as project:
        project.write_atomic("a.json", b"{}")
        with project.open_dir("sub", create=True) as sub:
            sub.write_atomic("b.txt", b"ok")
    paths.verify_tree(PROJECT_ID)
    assert paths.project_dir(PROJECT_ID) == paths.user_dir() / "projects" / PROJECT_ID


@pytest.mark.parametrize(
    "bad_id",
    [
        "",
        "abc",
        "g" * 32,
        "a" * 31,
        "a" * 33,
        "../" + "a" * 29,
        "a" * 31 + "/",
    ],
)
def test_invalid_project_id_rejected(tmp_path: Path, bad_id: str) -> None:
    paths = _paths(tmp_path)
    with pytest.raises(StorageError):
        paths.project_dir(bad_id)
    with pytest.raises(StorageError):
        paths.open_project(bad_id)
    with pytest.raises(StorageError):
        paths.verify_tree(bad_id)


@pytest.mark.parametrize("bad_name", ["", ".", "..", "a/b", "a..b", "x\x00y"])
def test_invalid_names_rejected(tmp_path: Path, bad_name: str) -> None:
    paths = _paths(tmp_path)
    with paths.open_user() as user:
        before = user.listdir()
        with pytest.raises(StorageError):
            user.open_dir(bad_name)
        with pytest.raises(StorageError):
            user.open_read(bad_name)
        with pytest.raises(StorageError):
            user.write_atomic(bad_name, b"x")
        with pytest.raises(StorageError):
            user.remove_file(bad_name)
        assert user.listdir() == before


def test_symlinks_rejected_and_witness_untouched(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    witness = outside / "witness.txt"
    witness.write_bytes(b"TEMOIN")
    paths = _paths(tmp_path)

    with paths.open_user() as user:
        link_file = paths.user_dir() / "link_file"
        link_dir = paths.user_dir() / "link_dir"
        os.symlink(witness, link_file)
        os.symlink(outside, link_dir)

        with pytest.raises(StorageError):
            user.open_read("link_file")
        with pytest.raises(StorageError):
            user.open_dir("link_dir")
        with pytest.raises(StorageError):
            user.open_dir("link_dir", create=True)

        # Remplacer le lien par un fichier atomique ne touche pas la cible.
        user.write_atomic("link_file", b"remplacement")
        assert witness.read_bytes() == b"TEMOIN"
        with user.open_read("link_file") as handle:
            assert handle.read() == b"remplacement"

        # Supprimer le lien supprime le lien, jamais la cible.
        user.remove_file("link_file")
        assert witness.read_bytes() == b"TEMOIN"
        assert not link_file.exists()


def test_directory_replaced_by_symlink_between_steps(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    witness = outside / "witness.txt"
    witness.write_bytes(b"TEMOIN")
    paths = _paths(tmp_path)

    with paths.open_user() as user:
        child = user.open_dir("projet", create=True)
        child.close()
        # Substitution déterministe entre l'ouverture du parent et l'accès à l'enfant.
        os.rmdir(paths.user_dir() / "projet")
        os.symlink(outside, paths.user_dir() / "projet")
        with pytest.raises(StorageError):
            user.open_dir("projet")
        assert witness.read_bytes() == b"TEMOIN"


@pytest.mark.slow
def test_concurrent_directory_substitution_never_escapes(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    witness = outside / "witness.txt"
    witness.write_bytes(b"TEMOIN")
    paths = _paths(tmp_path)
    with paths.open_user() as user:
        target = paths.user_dir() / "target"
        stop = threading.Event()

        def swapper() -> None:
            while not stop.is_set():
                try:
                    if target.is_symlink():
                        target.unlink()
                    elif target.exists():
                        for entry in target.iterdir():
                            entry.unlink()
                        target.rmdir()
                except OSError:
                    pass
                try:
                    if not target.exists() and not target.is_symlink():
                        if os.urandom(1)[0] % 2:
                            os.symlink(outside, target)
                        else:
                            target.mkdir(mode=0o700)
                except OSError:
                    pass

        thread = threading.Thread(target=swapper, daemon=True)
        thread.start()
        try:
            for _ in range(150):
                try:
                    opened = user.open_dir("target")
                except StorageError:
                    continue
                try:
                    opened.write_atomic("probe", b"x")
                except StorageError:
                    pass
                finally:
                    opened.close()
        finally:
            stop.set()
            thread.join(timeout=5)

        assert witness.read_bytes() == b"TEMOIN"
        assert not (outside / "probe").exists()


def test_hardlink_fifo_and_specials_rejected(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    witness = outside / "witness.txt"
    witness.write_bytes(b"TEMOIN")
    paths = _paths(tmp_path)
    _create_project(paths)

    with paths.open_user() as user:
        os.link(witness, paths.user_dir() / "hardlink")
        with pytest.raises(StorageError):
            user.open_read("hardlink")
        assert witness.read_bytes() == b"TEMOIN"
        user.remove_file("hardlink")
        assert witness.read_bytes() == b"TEMOIN"

        os.mkfifo(paths.user_dir() / "fifo")
        with pytest.raises(StorageError):
            user.open_read("fifo")

    # verify_tree refuse chaque type de lien/fichier spécial.
    project_path = paths.project_dir(PROJECT_ID)
    os.symlink(witness, project_path / "link")
    with pytest.raises(StorageError):
        paths.verify_tree(PROJECT_ID)
    (project_path / "link").unlink()

    os.link(witness, project_path / "hard")
    with pytest.raises(StorageError):
        paths.verify_tree(PROJECT_ID)
    (project_path / "hard").unlink()

    os.mkfifo(project_path / "pipe")
    with pytest.raises(StorageError):
        paths.verify_tree(PROJECT_ID)
    (project_path / "pipe").unlink()
    paths.verify_tree(PROJECT_ID)
    assert witness.read_bytes() == b"TEMOIN"


def test_write_atomic_interrupted_preserves_target_and_cleans_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _paths(tmp_path)
    with paths.open_user() as user:
        user.write_atomic("cible.txt", b"ancien")
        real_write = os.write
        calls = {"n": 0}

        def flaky_write(fd: int, data: object) -> int:
            calls["n"] += 1
            if calls["n"] == 1:
                raw = bytes(memoryview(data))  # type: ignore[arg-type]
                return real_write(fd, raw[:1])
            raise OSError("interruption simulée")

        monkeypatch.setattr(os, "write", flaky_write)
        with pytest.raises(StorageError):
            user.write_atomic("cible.txt", b"nouveau-contenu")

        assert user.listdir() == ["cible.txt"]
        with user.open_read("cible.txt") as handle:
            assert handle.read() == b"ancien"


def test_read_versioned_json_and_unknown_version(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    with paths.open_user() as user:
        user.write_atomic(
            "ok.json", json.dumps({"schema_version": 1, "valeur": 42}).encode("utf-8")
        )
        assert read_versioned_json(user, "ok.json", 1) == {
            "schema_version": 1,
            "valeur": 42,
        }

        user.write_atomic(
            "futur.json", json.dumps({"schema_version": 2, "valeur": 1}).encode("utf-8")
        )
        before = user.listdir()
        with pytest.raises(SchemaVersionError):
            read_versioned_json(user, "futur.json", 1)
        assert user.listdir() == before

        user.write_atomic("sans.json", b'{"valeur": 1}')
        with pytest.raises(SchemaVersionError):
            read_versioned_json(user, "sans.json", 1)

        user.write_atomic("invalide.json", b"not json")
        with pytest.raises(StorageError):
            read_versioned_json(user, "invalide.json", 1)


def test_open_external_project_web_refused_desktop_ok(tmp_path: Path) -> None:
    external = tmp_path / "external"
    external.mkdir()
    (external / "f.txt").write_bytes(b"externe")

    web_paths = _paths(tmp_path, mode="web")
    with pytest.raises(StorageError):
        web_paths.open_external_project(external)

    desktop_paths = _paths(tmp_path, mode="desktop")
    with (
        desktop_paths.open_external_project(external) as opened,
        opened.open_read("f.txt") as handle,
    ):
        assert handle.read() == b"externe"

    link = tmp_path / "external_link"
    os.symlink(external, link)
    with pytest.raises(StorageError):
        desktop_paths.open_external_project(link)


def test_remove_tree_does_not_follow_symlinks(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    witness = outside / "witness.txt"
    witness.write_bytes(b"TEMOIN")
    paths = _paths(tmp_path)

    with paths.open_user() as user:
        with user.open_dir("arbre", create=True) as tree:
            tree.write_atomic("interne.txt", b"ok")
        os.symlink(outside, paths.user_dir() / "arbre" / "lien")
        user.remove_tree("arbre")
        assert not (paths.user_dir() / "arbre").exists()
        assert witness.read_bytes() == b"TEMOIN"
        assert outside.is_dir()
