"""Services de gestion des datasets V3 (T32.2).

Les fichiers importés sont copiés dans ``datasets/`` avec leur empreinte et
toutes les opérations passent par ``StoragePaths``/``SafeDir``.
"""

from __future__ import annotations

import hashlib
import inspect
import io
import json
import os
import re
import stat
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from app.core.context import RuntimeContext
from app.core.io import read_versioned_json
from app.core.storage import SafeDir, StoragePaths
from app.data.importers import (
    import_csv,
    import_json,
    import_parquet,
    import_sas,
    import_sav,
    import_stata,
    import_xlsx,
    import_xml,
)
from app.data.manipulation import (
    aggregate_by,
    drop_duplicates,
    pivot_longer,
    pivot_wider,
    sample_rows,
    transpose_dataset,
)
from app.data.missing import impute_simple, recode_missing
from app.data.transform_log import TransformLog, TransformStep
from app.data.transforms import (
    center,
    compute_variable,
    discretize,
    extract_date_parts,
    recode_values,
    standardize,
)
from app.errors import InvalidMethodInputError, StorageError
from app.services.projects import open_project

DATASET_SCHEMA_VERSION = 1
METADATA_FILE = "metadata.json"
TRANSFORM_LOG_FILE = "transform_log.json"
CURRENT_DATA_FILE = "data.csv"
_DATASET_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_READ_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK
_SOURCE_IMPORTERS: dict[str, tuple[str, Callable[[str], Any]]] = {
    ".csv": ("csv", import_csv),
    ".tsv": ("csv", import_csv),
    ".txt": ("csv", import_csv),
    ".xlsx": ("xlsx", import_xlsx),
    ".xls": ("xlsx", import_xlsx),
    ".json": ("json", import_json),
    ".jsonl": ("json", import_json),
    ".parquet": ("parquet", import_parquet),
    ".dta": ("stata", import_stata),
    ".sav": ("sav", import_sav),
    ".sas7bdat": ("sas", import_sas),
    ".xml": ("xml", import_xml),
}

_TRANSFORMERS: dict[str, Callable[..., tuple[pd.DataFrame, TransformStep]]] = {
    "recode": recode_values,
    "recode_values": recode_values,
    "compute": compute_variable,
    "compute_variable": compute_variable,
    "standardize": standardize,
    "center": center,
    "discretize": discretize,
    "extract_date_parts": extract_date_parts,
    "recode_missing": recode_missing,
    "impute_simple": impute_simple,
    "aggregate": aggregate_by,
    "aggregate_by": aggregate_by,
    "pivot_longer": pivot_longer,
    "pivot_wider": pivot_wider,
    "transpose": transpose_dataset,
    "transpose_dataset": transpose_dataset,
    "drop_duplicates": drop_duplicates,
    "sample_rows": sample_rows,
}


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _validate_dataset_id(dataset_id: str) -> str:
    if not isinstance(dataset_id, str) or not _DATASET_ID_RE.fullmatch(dataset_id):
        raise InvalidMethodInputError(
            "dataset_id invalide : 32 caractères hexadécimaux attendus."
        )
    return dataset_id


def _validate_dataset_name(name: str) -> str:
    if not isinstance(name, str):
        raise InvalidMethodInputError("Le nom du jeu de données doit être une chaîne.")
    cleaned = name.strip()
    if not cleaned:
        raise InvalidMethodInputError("Le nom du jeu de données ne peut pas être vide.")
    if len(cleaned) > 200:
        raise InvalidMethodInputError(
            "Le nom du jeu de données ne peut pas dépasser 200 caractères."
        )
    if "\x00" in cleaned or any(ord(char) < 32 for char in cleaned):
        raise InvalidMethodInputError(
            "Le nom du jeu de données contient des caractères de contrôle interdits."
        )
    return cleaned


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_external_file(path: str | Path) -> bytes:
    """Lit un fichier source choisi explicitement, sans suivre de lien."""
    try:
        raw_path = os.fspath(path)
    except TypeError as exc:
        raise InvalidMethodInputError("Chemin de fichier source invalide.") from exc
    if not isinstance(raw_path, str) or "\x00" in raw_path:
        raise InvalidMethodInputError("Chemin de fichier source invalide.")

    file_fd = -1
    try:
        file_fd = os.open(raw_path, _READ_FLAGS)
        file_stat = os.fstat(file_fd)
        if not stat.S_ISREG(file_stat.st_mode):
            raise StorageError(
                "Le fichier source n'est pas un fichier ordinaire."
            )
        if file_stat.st_nlink != 1:
            raise StorageError("Les liens physiques sont refusés pour l'import.")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(file_fd, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)
    except StorageError:
        raise
    except OSError as exc:
        raise StorageError(
            "Impossible de lire le fichier source à importer."
        ) from exc
    finally:
        if file_fd >= 0:
            os.close(file_fd)


def _open_datasets_dir(
    paths: StoragePaths,
    project_id: str,
    *,
    create: bool,
) -> SafeDir | None:
    with (
        paths.open_user() as user,
        user.open_dir("projects") as projects_dir,
        projects_dir.open_dir(project_id) as project_dir,
    ):
        try:
            return project_dir.open_dir("datasets", create=create)
        except StorageError as exc:
            if isinstance(exc.__cause__, FileNotFoundError):
                return None
            raise


def _open_dataset_dir(
    paths: StoragePaths,
    project_id: str,
    dataset_id: str,
) -> SafeDir:
    datasets_dir = _open_datasets_dir(paths, project_id, create=False)
    if datasets_dir is None:
        raise StorageError("Jeu de données introuvable.")
    with datasets_dir:
        return datasets_dir.open_dir(dataset_id, create=False)


def _write_versioned_json(directory: SafeDir, name: str, payload: dict[str, Any]) -> None:
    directory.write_atomic(
        name,
        json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8"),
    )


def _read_dataset_metadata(dataset_dir: SafeDir, dataset_id: str) -> dict[str, Any]:
    data = read_versioned_json(dataset_dir, METADATA_FILE, DATASET_SCHEMA_VERSION)
    if data.get("dataset_id") != dataset_id:
        raise StorageError("Métadonnées du jeu de données incohérentes.")
    return data


def _read_transform_log(dataset_dir: SafeDir) -> TransformLog:
    data = read_versioned_json(
        dataset_dir, TRANSFORM_LOG_FILE, DATASET_SCHEMA_VERSION
    )
    steps = data.get("steps")
    if not isinstance(steps, list):
        raise StorageError("Journal de transformations invalide.")
    return TransformLog.from_json(json.dumps({"steps": steps}))


def _write_transform_log(dataset_dir: SafeDir, log: TransformLog) -> None:
    payload = json.loads(log.to_json())
    payload = {"schema_version": DATASET_SCHEMA_VERSION, "steps": payload["steps"]}
    _write_versioned_json(dataset_dir, TRANSFORM_LOG_FILE, payload)


def _dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def _read_current_dataframe(dataset_dir: SafeDir) -> pd.DataFrame:
    with dataset_dir.open_read(CURRENT_DATA_FILE) as handle:
        raw = handle.read()
    try:
        return pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        raise StorageError("Impossible de relire les données stockées.") from exc


def _normalize_imported(result: Any) -> pd.DataFrame:
    if isinstance(result, tuple):
        result = result[0]
    if not isinstance(result, pd.DataFrame):
        raise InvalidMethodInputError(
            "L'import n'a pas produit un tableau de données valide."
        )
    return result


def _cleanup_dataset(
    paths: StoragePaths,
    project_id: str,
    dataset_id: str,
) -> None:
    datasets_dir = _open_datasets_dir(paths, project_id, create=False)
    if datasets_dir is None:
        return
    with datasets_dir:
        try:
            datasets_dir.remove_tree(dataset_id)
        except StorageError:
            pass


def import_dataset(
    ctx: RuntimeContext,
    project_id: str,
    path: str | Path,
    name: str | None = None,
) -> dict[str, Any]:
    """Importe un fichier via les importeurs existants et le copie dans le projet.

    La copie source est conservée dans ``datasets/<dataset_id>/source.<ext>``
    et l'instantané courant dans ``datasets/<dataset_id>/data.csv``.
    """
    paths = StoragePaths(ctx)
    open_project(ctx, project_id)

    source_path = Path(path)
    extension = source_path.suffix.lower()
    if extension not in _SOURCE_IMPORTERS:
        raise InvalidMethodInputError(
            f"Format de fichier non supporté : '{extension or '(aucune extension)'}'."
        )
    file_format, importer = _SOURCE_IMPORTERS[extension]

    dataset_name = _validate_dataset_name(
        name if name is not None else source_path.name
    )
    source_bytes = _read_external_file(source_path)
    source_sha256 = _sha256(source_bytes)

    dataset_id = uuid.uuid4().hex
    stored_source = f"source{extension}"
    datasets_dir = _open_datasets_dir(paths, project_id, create=True)
    if datasets_dir is None:
        raise StorageError("Impossible d'ouvrir le dossier des jeux de données.")

    created = False
    try:
        with datasets_dir:
            dataset_dir = datasets_dir.open_dir(dataset_id, create=True)
            created = True
        with dataset_dir:
            dataset_dir.write_atomic(stored_source, source_bytes)
            _write_transform_log(dataset_dir, TransformLog())

        # L'importeur V1/V2 reçoit un Path : verify_tree réduit le risque TOCTOU
        # (limite documentée §7.1). Le fichier lu est la copie confinée.
        paths.verify_tree(project_id)
        stored_path = (
            paths.project_dir(project_id) / "datasets" / dataset_id / stored_source
        )
        try:
            df = _normalize_imported(importer(str(stored_path)))
        except Exception as exc:
            raise InvalidMethodInputError(
                "Impossible d'importer le fichier de données : "
                "format invalide ou illisible."
            ) from exc

        csv_bytes = _dataframe_to_csv_bytes(df)
        now = _now_iso()
        metadata = {
            "schema_version": DATASET_SCHEMA_VERSION,
            "dataset_id": dataset_id,
            "project_id": project_id,
            "name": dataset_name,
            "original_filename": source_path.name,
            "file_format": file_format,
            "stored_source": stored_source,
            "data_filename": CURRENT_DATA_FILE,
            "source_sha256": source_sha256,
            "sha256": _sha256(csv_bytes),
            "size_bytes": len(source_bytes),
            "rows": len(df),
            "columns": len(df.columns),
            "created_at": now,
            "updated_at": now,
        }
        with _open_dataset_dir(paths, project_id, dataset_id) as dataset_dir:
            dataset_dir.write_atomic(CURRENT_DATA_FILE, csv_bytes)
            _write_versioned_json(dataset_dir, METADATA_FILE, metadata)
        return metadata
    except BaseException:
        if created:
            _cleanup_dataset(paths, project_id, dataset_id)
        raise


def list_datasets(ctx: RuntimeContext, project_id: str) -> list[dict[str, Any]]:
    """Liste les jeux de données d'un projet."""
    paths = StoragePaths(ctx)
    open_project(ctx, project_id)
    datasets_dir = _open_datasets_dir(paths, project_id, create=False)
    if datasets_dir is None:
        return []

    datasets: list[dict[str, Any]] = []
    with datasets_dir:
        for entry in datasets_dir.listdir():
            if not _DATASET_ID_RE.fullmatch(entry):
                continue
            with datasets_dir.open_dir(entry) as dataset_dir:
                datasets.append(_read_dataset_metadata(dataset_dir, entry))
    datasets.sort(key=lambda item: (item["created_at"], item["dataset_id"]))
    return datasets


def get_dataset(
    ctx: RuntimeContext,
    project_id: str,
    dataset_id: str,
) -> dict[str, Any]:
    """Retourne les métadonnées d'un jeu de données."""
    _validate_dataset_id(dataset_id)
    paths = StoragePaths(ctx)
    with _open_dataset_dir(paths, project_id, dataset_id) as dataset_dir:
        return _read_dataset_metadata(dataset_dir, dataset_id)


def load_dataset(
    ctx: RuntimeContext,
    project_id: str,
    dataset_id: str,
) -> pd.DataFrame:
    """Charge l'instantané courant d'un jeu de données."""
    _validate_dataset_id(dataset_id)
    paths = StoragePaths(ctx)
    with _open_dataset_dir(paths, project_id, dataset_id) as dataset_dir:
        _read_dataset_metadata(dataset_dir, dataset_id)
        return _read_current_dataframe(dataset_dir)


def get_transform_log(
    ctx: RuntimeContext,
    project_id: str,
    dataset_id: str,
) -> TransformLog:
    """Retourne le journal de transformations d'un jeu de données."""
    _validate_dataset_id(dataset_id)
    paths = StoragePaths(ctx)
    with _open_dataset_dir(paths, project_id, dataset_id) as dataset_dir:
        _read_dataset_metadata(dataset_dir, dataset_id)
        return _read_transform_log(dataset_dir)


def apply_transform(
    ctx: RuntimeContext,
    project_id: str,
    dataset_id: str,
    operation: str,
    params: dict[str, Any] | None = None,
    **kwargs: Any,
) -> tuple[pd.DataFrame, TransformStep]:
    """Applique une transformation existante et persiste données et journal."""
    _validate_dataset_id(dataset_id)
    if not isinstance(operation, str) or operation not in _TRANSFORMERS:
        raise InvalidMethodInputError(
            f"Transformation inconnue : {operation!r}."
        )
    if params is not None and kwargs:
        raise InvalidMethodInputError(
            "Fournir soit 'params', soit des arguments nommés, pas les deux."
        )
    transform_params: dict[str, Any] = (
        {} if params is None else (dict(params) if isinstance(params, dict) else {})
    )
    if params is not None and not isinstance(params, dict):
        raise InvalidMethodInputError("'params' doit être un dictionnaire.")
    if kwargs:
        transform_params = dict(kwargs)

    transformer = _TRANSFORMERS[operation]
    signature = inspect.signature(transformer)
    try:
        signature.bind(None, **transform_params)
    except TypeError as exc:
        raise InvalidMethodInputError(
            f"Paramètres invalides pour la transformation '{operation}' : {exc}"
        ) from exc

    paths = StoragePaths(ctx)
    with _open_dataset_dir(paths, project_id, dataset_id) as dataset_dir:
        metadata = _read_dataset_metadata(dataset_dir, dataset_id)
        df = _read_current_dataframe(dataset_dir)
        log = _read_transform_log(dataset_dir)

        new_df, step = transformer(df, **transform_params)

        if not isinstance(new_df, pd.DataFrame) or not isinstance(step, TransformStep):
            raise StorageError("Résultat de transformation invalide.")

        csv_bytes = _dataframe_to_csv_bytes(new_df)
        log.add(step)
        metadata = {
            **metadata,
            "sha256": _sha256(csv_bytes),
            "rows": len(new_df),
            "columns": len(new_df.columns),
            "updated_at": _now_iso(),
        }
        dataset_dir.write_atomic(CURRENT_DATA_FILE, csv_bytes)
        _write_transform_log(dataset_dir, log)
        _write_versioned_json(dataset_dir, METADATA_FILE, metadata)
        return new_df, step
