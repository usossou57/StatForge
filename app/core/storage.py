"""Stockage confiné par descripteurs de fichiers (spec V3 §7.1)."""

from __future__ import annotations

import inspect
import os
import re
import secrets
import shutil
import stat
from pathlib import Path
from typing import BinaryIO, Self

from app.core.context import RuntimeContext
from app.errors import StorageError

_PROJECT_ID_RE = re.compile(r"^[0-9a-fA-F]{32}$")
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
_READ_FILE_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK


def _ensure_platform_supported() -> None:
    """Vérifie que les primitives de confinement nécessaires existent (règle 6)."""
    if os.name != "posix":
        raise StorageError(
            "Plateforme non supportée : ce système ne fournit pas les primitives "
            "de stockage confiné requises."
        )

    required_flags = ("O_DIRECTORY", "O_NOFOLLOW", "O_CLOEXEC", "O_NONBLOCK")
    missing_flags = [flag for flag in required_flags if not hasattr(os, flag)]
    if missing_flags:
        raise StorageError(
            "Plateforme non supportée : primitives manquantes "
            f"({', '.join(missing_flags)})."
        )

    supported: set[object] = set(getattr(os, "supports_dir_fd", ()))
    required_funcs = (
        ("open", os.open),
        ("mkdir", os.mkdir),
        ("unlink", os.unlink),
        ("rename", os.rename),
        ("stat", os.stat),
    )
    missing_funcs = [name for name, func in required_funcs if func not in supported]
    if missing_funcs:
        raise StorageError(
            "Plateforme non supportée : opérations relatives par descripteur "
            f"manquantes ({', '.join(missing_funcs)})."
        )

    rmtree = shutil.rmtree
    if not getattr(rmtree, "avoids_symlink_attacks", False):
        raise StorageError(
            "Plateforme non supportée : suppression récursive sans suivi de liens indisponible."
        )
    if "dir_fd" not in inspect.signature(rmtree).parameters:
        raise StorageError(
            "Plateforme non supportée : suppression récursive par descripteur indisponible."
        )


def _validate_component(name: str, label: str = "nom") -> str:
    """Valide un nom qui doit être un unique composant de chemin."""
    if not isinstance(name, str):
        raise StorageError(f"{label} invalide : chaîne attendue.")
    if name == "" or name in {".", ".."} or "/" in name or ".." in name or "\x00" in name:
        raise StorageError(f"{label} invalide : composant de chemin interdit.")
    return name


def _validate_project_id(project_id: str) -> str:
    """Valide un identifiant de projet (hexadécimal, 32 caractères)."""
    if not isinstance(project_id, str) or not _PROJECT_ID_RE.fullmatch(project_id):
        raise StorageError(
            "project_id invalide : 32 caractères hexadécimaux attendus."
        )
    return project_id


class SafeDir:
    """Dossier ouvert, manipulé par descripteur. Tout `name` est un seul composant."""

    def __init__(self, fd: int) -> None:
        _ensure_platform_supported()
        try:
            st = os.fstat(fd)
        except OSError as exc:
            raise StorageError("Descripteur de dossier invalide.") from exc
        if not stat.S_ISDIR(st.st_mode):
            os.close(fd)
            raise StorageError("Le descripteur ne référence pas un dossier.")
        self._fd = fd

    def _ensure_open(self) -> int:
        if self._fd < 0:
            raise StorageError("Dossier de stockage déjà fermé.")
        return self._fd

    def __enter__(self) -> Self:
        self._ensure_open()
        return self

    def __exit__(self, *exc: object) -> None:
        if self._fd >= 0:
            try:
                os.close(self._fd)
            finally:
                self._fd = -1

    def close(self) -> None:
        """Ferme le descripteur du dossier (idempotent)."""
        self.__exit__()

    def open_dir(self, name: str, create: bool = False) -> Self:
        """Ouvre un sous-dossier par son nom, sans suivre de lien symbolique."""
        fd = self._ensure_open()
        _validate_component(name, "nom de dossier")

        created = False
        if create:
            try:
                os.mkdir(name, 0o700, dir_fd=fd)
                created = True
            except FileExistsError:
                created = False
            except OSError as exc:
                raise StorageError(
                    f"Impossible de créer le dossier demandé ({name!r})."
                ) from exc

        child_fd = -1
        try:
            child_fd = os.open(name, _DIR_FLAGS, dir_fd=fd)
            st = os.fstat(child_fd)
            if not stat.S_ISDIR(st.st_mode):
                raise StorageError("La cible n'est pas un dossier.")
            if created:
                os.fchmod(child_fd, 0o700)
        except StorageError:
            if child_fd >= 0:
                os.close(child_fd)
            raise
        except OSError as exc:
            if child_fd >= 0:
                os.close(child_fd)
            raise StorageError(
                f"Impossible d'ouvrir le dossier demandé ({name!r}) sans suivre de lien."
            ) from exc

        return type(self)(child_fd)

    def open_read(self, name: str) -> BinaryIO:
        """Ouvre un fichier ordinaire en lecture, sans lien ni fichier spécial."""
        fd = self._ensure_open()
        _validate_component(name, "nom de fichier")

        file_fd = -1
        try:
            file_fd = os.open(name, _READ_FILE_FLAGS, dir_fd=fd)
            st = os.fstat(file_fd)
            if not stat.S_ISREG(st.st_mode):
                raise StorageError("Le fichier demandé n'est pas un fichier ordinaire.")
            if st.st_nlink != 1:
                raise StorageError("Les liens physiques sont refusés.")
            return os.fdopen(file_fd, "rb")
        except StorageError:
            if file_fd >= 0:
                os.close(file_fd)
            raise
        except OSError as exc:
            if file_fd >= 0:
                os.close(file_fd)
            raise StorageError(
                f"Impossible de lire le fichier demandé ({name!r})."
            ) from exc

    def write_atomic(self, name: str, data: bytes, mode: int = 0o600) -> None:
        """Écrit un fichier de façon atomique dans ce dossier."""
        fd = self._ensure_open()
        _validate_component(name, "nom de fichier")

        temp_flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | os.O_NOFOLLOW
            | os.O_CLOEXEC
        )
        temp_name = ""
        temp_fd = -1
        last_exc: OSError | None = None
        for _ in range(8):
            temp_name = f".tmp-{secrets.token_hex(16)}"
            try:
                temp_fd = os.open(temp_name, temp_flags, 0o600, dir_fd=fd)
                break
            except FileExistsError as exc:
                last_exc = exc
            except OSError as exc:
                raise StorageError(
                    "Impossible de créer un fichier temporaire d'écriture."
                ) from exc
        if temp_fd < 0:
            raise StorageError("Impossible de créer un fichier temporaire d'écriture.") from last_exc

        temp_exists = True
        try:
            os.fchmod(temp_fd, mode)
            view = memoryview(data)
            while len(view) > 0:
                written = os.write(temp_fd, view)
                if written <= 0:
                    raise OSError("Écriture incomplète.")
                view = view[written:]
            os.fsync(temp_fd)
            os.close(temp_fd)
            temp_fd = -1
            os.replace(temp_name, name, src_dir_fd=fd, dst_dir_fd=fd)
            temp_exists = False
            os.fsync(fd)
        except BaseException as exc:
            if temp_fd >= 0:
                try:
                    os.close(temp_fd)
                except OSError:
                    pass
            if temp_exists:
                try:
                    os.unlink(temp_name, dir_fd=fd)
                except OSError:
                    pass
            if isinstance(exc, StorageError):
                raise
            if isinstance(exc, OSError):
                raise StorageError(
                    f"Écriture atomique échouée pour le fichier ({name!r})."
                ) from exc
            raise

    def listdir(self) -> list[str]:
        """Liste les entrées du dossier ouvert."""
        fd = self._ensure_open()
        try:
            entries = os.listdir(fd)
        except OSError as exc:
            raise StorageError("Impossible de lister le dossier.") from exc
        if isinstance(entries, list) and entries and isinstance(entries[0], bytes):  # pragma: no cover
            return sorted(e.decode("utf-8", "surrogateescape") for e in entries)  # type: ignore[union-attr]
        return sorted(entries)

    def remove_file(self, name: str) -> None:
        """Supprime un fichier ou un lien sans jamais suivre la cible."""
        fd = self._ensure_open()
        _validate_component(name, "nom de fichier")
        try:
            os.unlink(name, dir_fd=fd)
        except OSError as exc:
            raise StorageError(
                f"Impossible de supprimer le fichier demandé ({name!r})."
            ) from exc

    def remove_tree(self, name: str) -> None:
        """Supprime un sous-dossier sans suivre de lien symbolique."""
        fd = self._ensure_open()
        _validate_component(name, "nom de dossier")
        try:
            shutil.rmtree(name, dir_fd=fd)
        except OSError as exc:
            raise StorageError(
                f"Impossible de supprimer le dossier demandé ({name!r})."
            ) from exc


class StoragePaths:
    """Point d'entrée unique vers les fichiers d'un utilisateur (T29)."""

    def __init__(self, ctx: RuntimeContext) -> None:
        _ensure_platform_supported()
        self._ctx = ctx
        self._data_root = Path(ctx.data_root).expanduser().resolve()

    def _open_root(self, create: bool = True) -> SafeDir:
        created = False
        root_fd = -1
        try:
            root_fd = os.open(self._data_root, _DIR_FLAGS)
        except FileNotFoundError:
            if not create:
                raise StorageError("Racine de données introuvable.") from None
            try:
                os.makedirs(self._data_root, mode=0o700, exist_ok=True)
                created = True
                root_fd = os.open(self._data_root, _DIR_FLAGS)
            except OSError as exc:
                raise StorageError("Impossible de créer la racine de données.") from exc
        except OSError as exc:
            raise StorageError("Impossible d'ouvrir la racine de données.") from exc

        try:
            st = os.fstat(root_fd)
            if not stat.S_ISDIR(st.st_mode):
                raise StorageError("La racine de données n'est pas un dossier.")
            if created:
                os.fchmod(root_fd, 0o700)
        except StorageError:
            os.close(root_fd)
            raise
        except OSError as exc:
            os.close(root_fd)
            raise StorageError("Racine de données invalide.") from exc
        return SafeDir(root_fd)

    def open_user(self) -> SafeDir:
        """Ouvre (et crée si besoin) le dossier de l'utilisateur du contexte."""
        user_id = _validate_component(self._ctx.user_id, "user_id")
        with (
            self._open_root(create=True) as root,
            root.open_dir("users", create=True) as users,
        ):
            return users.open_dir(user_id, create=True)

    def open_project(self, project_id: str) -> SafeDir:
        """Ouvre le dossier d'un projet existant de l'utilisateur."""
        project_id = _validate_project_id(project_id)
        with (
            self.open_user() as user_dir,
            user_dir.open_dir("projects", create=False) as projects,
        ):
            return projects.open_dir(project_id, create=False)

    def open_external_project(self, path: Path) -> SafeDir:
        """Desktop seulement : projet V1/V2 choisi explicitement. Refusé en web."""
        if self._ctx.mode != "desktop":
            raise StorageError("Ouverture d'un projet externe refusée en mode web.")
        candidate = Path(path).expanduser()
        try:
            fd = os.open(candidate, _DIR_FLAGS)
            st = os.fstat(fd)
            if not stat.S_ISDIR(st.st_mode):
                os.close(fd)
                raise StorageError("Le chemin externe n'est pas un dossier.")
        except StorageError:
            raise
        except OSError as exc:
            raise StorageError(
                "Impossible d'ouvrir le projet externe sans suivre de lien."
            ) from exc
        return SafeDir(fd)

    def user_dir(self) -> Path:
        """Chemin du dossier utilisateur (pour les fonctions V1/V2 acceptant un Path)."""
        user_id = _validate_component(self._ctx.user_id, "user_id")
        return self._data_root / "users" / user_id

    def project_dir(self, project_id: str) -> Path:
        """Chemin du dossier projet (pour les fonctions V1/V2 acceptant un Path)."""
        project_id = _validate_project_id(project_id)
        return self.user_dir() / "projects" / project_id

    def verify_tree(self, project_id: str) -> None:
        """Refuse tout lien ou fichier spécial avant de transmettre un Path."""
        with self.open_project(project_id) as project_dir:
            try:
                _verify_directory_fd(project_dir._fd)
            except OSError as exc:
                raise StorageError(
                    "Arborescence du projet invalide : accès refusé."
                ) from exc


def _verify_directory_fd(fd: int) -> None:
    """Vérifie récursivement qu'un dossier ne contient que fichiers/dossiers sûrs."""
    for name in os.listdir(fd):
        entry = os.stat(name, dir_fd=fd, follow_symlinks=False)
        mode = entry.st_mode
        if stat.S_ISLNK(mode):
            raise StorageError("Lien symbolique interdit dans le projet.")
        if stat.S_ISDIR(mode):
            child_fd = os.open(name, _DIR_FLAGS, dir_fd=fd)
            try:
                child_stat = os.fstat(child_fd)
                if not stat.S_ISDIR(child_stat.st_mode):
                    raise StorageError("La cible n'est pas un dossier.")
                _verify_directory_fd(child_fd)
            finally:
                os.close(child_fd)
        elif stat.S_ISREG(mode):
            if entry.st_nlink != 1:
                raise StorageError("Lien physique interdit dans le projet.")
            child_fd = os.open(name, _READ_FILE_FLAGS, dir_fd=fd)
            try:
                child_stat = os.fstat(child_fd)
                if not stat.S_ISREG(child_stat.st_mode) or child_stat.st_nlink != 1:
                    raise StorageError("Fichier non ordinaire ou lié interdit dans le projet.")
            finally:
                os.close(child_fd)
        else:
            raise StorageError("Fichier spécial interdit dans le projet.")
