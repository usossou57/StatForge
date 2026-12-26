"""Lecture/écriture de fichiers JSON versionnés (spec V3 §7.1)."""

from __future__ import annotations

import json

from app.core.storage import SafeDir
from app.errors import SchemaVersionError, StorageError


def read_versioned_json(directory: SafeDir, name: str, supported_version: int) -> dict:
    """Lit un JSON versionné depuis un dossier confiné.

    Refuse un JSON invalide, un objet non-dictionnaire, ou une version de schéma
    absente ou différente de ``supported_version`` (aucune écriture n'est faite).
    """
    with directory.open_read(name) as handle:
        raw = handle.read()

    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise StorageError("Fichier JSON invalide ou illisible.") from exc

    if not isinstance(data, dict):
        raise StorageError("Le contenu JSON doit être un objet.")

    version = data.get("schema_version")
    if isinstance(version, bool) or not isinstance(version, int):
        raise SchemaVersionError(
            "Champ schema_version absent ou invalide dans le fichier JSON."
        )
    if version != supported_version:
        raise SchemaVersionError(
            f"Version de schéma {version} non supportée "
            f"(version attendue : {supported_version})."
        )
    return data
