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
import shutil
import stat
import tempfile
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
from app.data.manager import DataManager
from app.data.manipulation import (
    aggregate_by,
    drop_duplicates,
    pivot_longer,
    pivot_wider,
    sample_rows,
    transpose_dataset,
)
from app.data.missing import impute_simple, recode_missing
from app.data.profiling import build_data_dictionary, profile_dataset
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
EDIT_STATE_FILE = "edit_state.json"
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


def _write_dataset_state(
    dataset_dir: SafeDir,
    metadata: dict[str, Any],
    df: pd.DataFrame,
    log: TransformLog,
) -> dict[str, Any]:
    csv_bytes = _dataframe_to_csv_bytes(df)
    updated = {
        **metadata,
        "sha256": _sha256(csv_bytes),
        "rows": len(df),
        "columns": len(df.columns),
        "updated_at": _now_iso(),
    }
    dataset_dir.write_atomic(CURRENT_DATA_FILE, csv_bytes)
    _write_transform_log(dataset_dir, log)
    _write_versioned_json(dataset_dir, METADATA_FILE, updated)
    return updated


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


def _snapshot_payload(df: pd.DataFrame, log: TransformLog) -> dict[str, Any]:
    return {
        "data_csv": df.to_csv(index=False),
        "log": json.loads(log.to_json()),
    }


def _snapshot_from_payload(payload: Any) -> tuple[pd.DataFrame, TransformLog]:
    if not isinstance(payload, dict):
        raise StorageError("État d'édition invalide.")
    data_csv = payload.get("data_csv")
    log_payload = payload.get("log")
    if not isinstance(data_csv, str) or not isinstance(log_payload, dict):
        raise StorageError("État d'édition invalide.")
    if data_csv:
        df = pd.read_csv(io.StringIO(data_csv))
    else:
        df = pd.DataFrame()
    try:
        log = TransformLog.from_json(json.dumps(log_payload))
    except (KeyError, TypeError, ValueError) as exc:
        raise StorageError("Journal de transformations invalide.") from exc
    return df, log


def _read_edit_state(
    dataset_dir: SafeDir,
) -> tuple[list[tuple[pd.DataFrame, TransformLog]], list[tuple[pd.DataFrame, TransformLog]]]:
    if EDIT_STATE_FILE not in dataset_dir.listdir():
        return [], []
    data = read_versioned_json(dataset_dir, EDIT_STATE_FILE, DATASET_SCHEMA_VERSION)
    undo_raw = data.get("undo", [])
    redo_raw = data.get("redo", [])
    if not isinstance(undo_raw, list) or not isinstance(redo_raw, list):
        raise StorageError("État d'édition invalide.")
    return (
        [_snapshot_from_payload(item) for item in undo_raw],
        [_snapshot_from_payload(item) for item in redo_raw],
    )


def _write_edit_state(
    dataset_dir: SafeDir,
    undo: list[tuple[pd.DataFrame, TransformLog]],
    redo: list[tuple[pd.DataFrame, TransformLog]],
) -> None:
    payload = {
        "schema_version": DATASET_SCHEMA_VERSION,
        "undo": [_snapshot_payload(df, log) for df, log in undo],
        "redo": [_snapshot_payload(df, log) for df, log in redo],
    }
    _write_versioned_json(dataset_dir, EDIT_STATE_FILE, payload)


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


def import_dataset_bytes(
    ctx: RuntimeContext,
    project_id: str,
    filename: str,
    data: bytes,
) -> dict[str, Any]:
    """Importe un fichier fourni en mémoire (upload UI) via ``import_dataset``."""
    if not isinstance(filename, str):
        raise InvalidMethodInputError("Nom de fichier invalide.")
    safe_name = Path(filename).name
    if not safe_name or safe_name in {".", ".."}:
        raise InvalidMethodInputError("Nom de fichier invalide.")
    extension = Path(safe_name).suffix.lower()
    if extension not in _SOURCE_IMPORTERS:
        raise InvalidMethodInputError(
            f"Format de fichier non supporté : '{extension or '(aucune extension)'}'."
        )
    if not isinstance(data, (bytes, bytearray)):
        raise InvalidMethodInputError("Contenu de fichier invalide.")

    paths = StoragePaths(ctx)
    with paths.open_user():
        pass
    temp_dir = tempfile.mkdtemp(prefix=".upload-", dir=str(paths.user_dir()))
    try:
        temp_path = Path(temp_dir) / safe_name
        fd = os.open(temp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(bytes(data))
        return import_dataset(ctx, project_id, temp_path, name=safe_name)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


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


def get_dataset_overview(
    ctx: RuntimeContext,
    project_id: str,
    dataset_id: str,
) -> dict[str, Any]:
    """Retourne un aperçu prêt à afficher (dictionnaire, profil, statistiques)."""
    metadata = get_dataset(ctx, project_id, dataset_id)
    df = load_dataset(ctx, project_id, dataset_id)
    paths = StoragePaths(ctx)
    stored_source = str(metadata.get("stored_source", ""))
    source_path = (
        paths.project_dir(project_id) / "datasets" / dataset_id / stored_source
    )
    paths.verify_tree(project_id)
    data_dictionary = build_data_dictionary(
        df=df,
        dataset_name=str(metadata.get("name", "dataset")),
        source_path=str(source_path),
    )
    profile = profile_dataset(df)

    variables_table: list[dict[str, Any]] = []
    for var_name, var_info in data_dictionary.variables.items():
        missing_count = int(df[var_name].isna().sum()) if var_name in df.columns else 0
        variables_table.append(
            {
                "Nom": var_name,
                "Type": var_info.dtype,
                "Type sémantique": var_info.semantic_type or "N/A",
                "Modalités": ", ".join(var_info.levels[:5])
                if var_info.levels
                else "N/A",
                "Valeurs manquantes": missing_count,
            }
        )

    numeric_vars = [
        var_name
        for var_name, var_info in data_dictionary.variables.items()
        if var_info.dtype == "numeric" and var_name in df.columns
    ]
    numeric_describe = df[numeric_vars].describe() if numeric_vars else None

    categorical_vars = [
        var_name
        for var_name, var_info in data_dictionary.variables.items()
        if var_info.dtype == "categorical" and var_name in df.columns
    ]
    categorical_summaries: list[dict[str, Any]] = []
    for var in categorical_vars[:5]:
        categorical_summaries.append(
            {
                "var": var,
                "n_unique": int(df[var].nunique()),
                "top_values": df[var].value_counts().head(3).to_string(),
            }
        )

    return {
        "dataset_id": dataset_id,
        "project_id": project_id,
        "dataset_name": metadata.get("name", "dataset"),
        "rows": len(df),
        "columns": len(df.columns),
        "file_hash": data_dictionary.file_hash,
        "preview": df.head(10),
        "dictionary": data_dictionary,
        "profile": profile,
        "variables_table": variables_table,
        "numeric_describe": numeric_describe,
        "categorical_summaries": categorical_summaries,
    }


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

        log.add(step)
        _write_dataset_state(dataset_dir, metadata, new_df, log)
        return new_df, step


def apply_manual_edit(
    ctx: RuntimeContext,
    project_id: str,
    dataset_id: str,
    new_df: pd.DataFrame,
) -> tuple[pd.DataFrame, TransformStep | None]:
    """Applique une édition manuelle de l'UI et persiste données et journal."""
    _validate_dataset_id(dataset_id)
    if not isinstance(new_df, pd.DataFrame):
        raise InvalidMethodInputError("'new_df' doit être un DataFrame pandas.")
    paths = StoragePaths(ctx)
    with _open_dataset_dir(paths, project_id, dataset_id) as dataset_dir:
        metadata = _read_dataset_metadata(dataset_dir, dataset_id)
        df = _read_current_dataframe(dataset_dir)
        log = _read_transform_log(dataset_dir)
        undo, redo = _read_edit_state(dataset_dir)
        manager = DataManager(
            df=df,
            log=TransformLog.from_json(log.to_json()),
            _undo_stack=undo,
            _redo_stack=redo,
        )
        step = manager.apply_edit(
            new_df,
            operation="manual_edit",
            params={"source": "ui_data_editor"},
            columns_in=list(df.columns),
            columns_out=list(new_df.columns),
            code="# Édition manuelle via st.data_editor (UI)",
        )
        if step is None:
            return df, None
        _write_dataset_state(dataset_dir, metadata, manager.df, manager.log)
        _write_edit_state(dataset_dir, manager._undo_stack, manager._redo_stack)
        return manager.df, step


def _restore_dataset_edit(
    ctx: RuntimeContext,
    project_id: str,
    dataset_id: str,
    *,
    undo: bool,
) -> pd.DataFrame | None:
    _validate_dataset_id(dataset_id)
    paths = StoragePaths(ctx)
    with _open_dataset_dir(paths, project_id, dataset_id) as dataset_dir:
        metadata = _read_dataset_metadata(dataset_dir, dataset_id)
        df = _read_current_dataframe(dataset_dir)
        log = _read_transform_log(dataset_dir)
        undo_stack, redo_stack = _read_edit_state(dataset_dir)
        manager = DataManager(
            df=df,
            log=TransformLog.from_json(log.to_json()),
            _undo_stack=undo_stack,
            _redo_stack=redo_stack,
        )
        changed = manager.undo() if undo else manager.redo()
        if not changed:
            return None
        _write_dataset_state(dataset_dir, metadata, manager.df, manager.log)
        _write_edit_state(dataset_dir, manager._undo_stack, manager._redo_stack)
        return manager.df


def undo_dataset_edit(
    ctx: RuntimeContext,
    project_id: str,
    dataset_id: str,
) -> pd.DataFrame | None:
    """Annule la dernière édition manuelle persistée."""
    return _restore_dataset_edit(ctx, project_id, dataset_id, undo=True)


def redo_dataset_edit(
    ctx: RuntimeContext,
    project_id: str,
    dataset_id: str,
) -> pd.DataFrame | None:
    """Rétablit la dernière édition manuelle annulée."""
    return _restore_dataset_edit(ctx, project_id, dataset_id, undo=False)


def get_dataset_edit_view(
    ctx: RuntimeContext,
    project_id: str,
    dataset_id: str,
) -> dict[str, Any]:
    """Retourne l'état d'édition prêt à afficher par l'UI."""
    _validate_dataset_id(dataset_id)
    paths = StoragePaths(ctx)
    with _open_dataset_dir(paths, project_id, dataset_id) as dataset_dir:
        _read_dataset_metadata(dataset_dir, dataset_id)
        df = _read_current_dataframe(dataset_dir)
        log = _read_transform_log(dataset_dir)
        undo, redo = _read_edit_state(dataset_dir)
    rows = [
        {
            "step": step.step_id,
            "operation": step.operation,
            "lignes_avant": step.n_rows_before,
            "lignes_après": step.n_rows_after,
            "colonnes_entree": ", ".join(step.columns_in[:5]),
            "colonnes_sortie": ", ".join(step.columns_out[:5]),
        }
        for step in log.steps
    ]
    return {
        "df": df,
        "can_undo": bool(undo),
        "can_redo": bool(redo),
        "has_steps": bool(log.steps),
        "log_rows": rows,
        "script": log.to_python_script(),
    }
