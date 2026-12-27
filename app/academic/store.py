"""Persistance de academic.json (V3 T34.1).

Le fichier complète un projet V1/V2 ; son absence est normale.
"""

from __future__ import annotations


from app.academic.models import AcademicProject
from app.core.context import RuntimeContext
from app.core.storage import StoragePaths
from app.errors import StorageError

ACADEMIC_FILE = "academic.json"


def load_academic_project(ctx: RuntimeContext, project_id: str) -> AcademicProject | None:
    """Charge ``academic.json`` s'il existe.

    Retourne ``None`` si le fichier est absent (projet V1/V2 normal).
    Lève ``SchemaVersionError``/``StorageError`` si le fichier est présent mais invalide.
    """
    paths = StoragePaths(ctx)
    try:
        with paths.open_project(project_id) as project_dir:
            with project_dir.open_read(ACADEMIC_FILE) as handle:
                raw = handle.read()
    except StorageError as exc:
        if isinstance(exc.__cause__, FileNotFoundError):
            return None
        raise
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise StorageError("Fichier academic.json invalide ou illisible.") from exc
    return AcademicProject.from_json(text)


def save_academic_project(ctx: RuntimeContext, project: AcademicProject) -> None:
    """Écrit ``academic.json`` de façon atomique dans le projet."""
    if not isinstance(project, AcademicProject):
        raise StorageError("Projet académique invalide.")
    # Validation des liens avant écriture.
    project.validate_links()
    payload = project.to_json().encode("utf-8")
    paths = StoragePaths(ctx)
    with paths.open_project(project.project_id) as project_dir:
        project_dir.write_atomic(ACADEMIC_FILE, payload)
