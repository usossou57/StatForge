"""Services de gestion des projets V3 (T32.2).

Toute fonction publique reçoit ``ctx: RuntimeContext`` en premier argument.
L'identité vient du contexte et détermine le dossier utilisateur utilisé.
"""

from __future__ import annotations

import hashlib
import io
import json
import posixpath
import stat
import uuid
import zipfile
from datetime import UTC, datetime
from typing import Any

from app.academic.models import AcademicProject
from app.academic.templates import get_project_type_template, list_project_types
from app.core.context import RuntimeContext
from app.core.io import read_versioned_json
from app.core.storage import SafeDir, StoragePaths
from app.errors import InvalidMethodInputError, SchemaVersionError, StorageError

PROJECT_SCHEMA_VERSION = 1
PROJECT_FILE = "project.json"
_MAX_NAME_LENGTH = 200


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _validate_project_name(name: str) -> str:
    if not isinstance(name, str):
        raise InvalidMethodInputError("Le nom du projet doit être une chaîne.")
    cleaned = name.strip()
    if not cleaned:
        raise InvalidMethodInputError("Le nom du projet ne peut pas être vide.")
    if len(cleaned) > _MAX_NAME_LENGTH:
        raise InvalidMethodInputError(
            f"Le nom du projet ne peut pas dépasser {_MAX_NAME_LENGTH} caractères."
        )
    if "\x00" in cleaned or any(ord(char) < 32 for char in cleaned):
        raise InvalidMethodInputError(
            "Le nom du projet contient des caractères de contrôle interdits."
        )
    return cleaned


def get_project_type_options() -> list[dict[str, str]]:
    """Expose les types de projet pour l'UI."""
    return [
        {
            "document_type": t.document_type,
            "label_fr": t.label_fr,
            "description_fr": t.description_fr,
        }
        for t in list_project_types()
    ]


def _validate_description(description: str) -> str:
    if not isinstance(description, str):
        raise InvalidMethodInputError("La description du projet doit être une chaîne.")
    if "\x00" in description:
        raise InvalidMethodInputError(
            "La description du projet contient un caractère nul interdit."
        )
    return description


def _paths(ctx: RuntimeContext) -> StoragePaths:
    return StoragePaths(ctx)


def _open_projects_dir(
    paths: StoragePaths, *, create: bool
) -> SafeDir | None:
    """Ouvre le dossier ``projects`` de l'utilisateur du contexte."""
    with paths.open_user() as user:
        try:
            return user.open_dir("projects", create=create)
        except StorageError as exc:
            if isinstance(exc.__cause__, FileNotFoundError):
                return None
            raise


def _metadata_to_dict(data: dict[str, Any]) -> dict[str, Any]:
    meta = {
        "schema_version": int(data["schema_version"]),
        "project_id": data["project_id"],
        "name": data["name"],
        "description": data["description"],
        "created_at": data["created_at"],
        "updated_at": data.get("updated_at", data["created_at"]),
    }
    for key in ("imported", "imported_from", "imported_at"):
        if key in data:
            meta[key] = data[key]
    return meta


def _read_project(project_dir: SafeDir, project_id: str) -> dict[str, Any]:
    data = read_versioned_json(project_dir, PROJECT_FILE, PROJECT_SCHEMA_VERSION)
    metadata = _metadata_to_dict(data)
    if metadata["project_id"] != project_id:
        raise StorageError("Métadonnées du projet incohérentes.")
    return metadata


def _write_project(project_dir: SafeDir, metadata: dict[str, Any]) -> None:
    payload = json.dumps(metadata, ensure_ascii=False, indent=2).encode("utf-8")
    project_dir.write_atomic(PROJECT_FILE, payload)


def _write_initial_academic(
    project_dir: SafeDir,
    project_id: str,
    title: str,
    document_type: str,
) -> None:
    try:
        get_project_type_template(document_type)
    except KeyError as exc:
        raise InvalidMethodInputError(str(exc)) from exc
    project = AcademicProject(
        project_id=project_id,
        title=title,
        document_type=document_type,  # type: ignore[arg-type]
    )
    project_dir.write_atomic("academic.json", project.to_json().encode("utf-8"))


def create_project(
    ctx: RuntimeContext,
    name: str,
    description: str = "",
    document_type: str = "analysis",
) -> str:
    """Crée un projet vide et retourne son identifiant (32 caractères hex)."""
    cleaned_name = _validate_project_name(name)
    cleaned_description = _validate_description(description)
    paths = _paths(ctx)

    with paths.open_user() as user, user.open_dir(
        "projects", create=True
    ) as projects_dir:
        project_id = ""
        project_dir: SafeDir | None = None
        existing = set(projects_dir.listdir())
        for _ in range(8):
            candidate = uuid.uuid4().hex
            if candidate in existing:
                continue
            try:
                project_dir = projects_dir.open_dir(candidate, create=True)
                project_id = candidate
                break
            except StorageError:
                # Entrée existante ou inutilisable : on tente un autre identifiant.
                continue
        if project_dir is None or not project_id:
            raise StorageError("Impossible de créer le dossier du projet.")

        with project_dir:
            now = _now_iso()
            metadata = {
                "schema_version": PROJECT_SCHEMA_VERSION,
                "project_id": project_id,
                "name": cleaned_name,
                "description": cleaned_description,
                "created_at": now,
                "updated_at": now,
            }
            try:
                _write_project(project_dir, metadata)
                _write_initial_academic(project_dir, project_id, cleaned_name, document_type)
            except BaseException:
                projects_dir.remove_tree(project_id)
                raise
        return project_id


def list_projects(ctx: RuntimeContext) -> list[dict[str, Any]]:
    """Liste les projets de l'utilisateur du contexte, du plus récent au plus ancien."""
    paths = _paths(ctx)
    projects_dir = _open_projects_dir(paths, create=False)
    if projects_dir is None:
        return []

    projects: list[dict[str, Any]] = []
    with projects_dir as opened_projects:
        for name in opened_projects.listdir():
            if len(name) != 32:
                continue
            try:
                uuid.UUID(hex=name)
            except ValueError:
                continue
            project_id = name
            with opened_projects.open_dir(project_id) as project_dir:
                projects.append(_read_project(project_dir, project_id))

    projects.sort(key=lambda item: (item["created_at"], item["project_id"]), reverse=True)
    return projects


def open_project(ctx: RuntimeContext, project_id: str) -> dict[str, Any]:
    """Ouvre un projet existant et retourne ses métadonnées."""
    paths = _paths(ctx)
    with paths.open_project(project_id) as project_dir:
        return _read_project(project_dir, project_id)


def delete_project(
    ctx: RuntimeContext,
    project_id: str,
    confirm: bool = False,
) -> None:
    """Supprime définitivement un projet après confirmation explicite."""
    if confirm is not True:
        raise InvalidMethodInputError(
            "Suppression refusée : confirmation explicite requise (confirm=True)."
        )
    paths = _paths(ctx)
    with paths.open_user() as user, user.open_dir("projects") as projects_dir:
        projects_dir.remove_tree(project_id)


# --- T34.3: analyses du projet (liens, statut d'obsolescence) ---

def _get_academic_or_default(ctx: RuntimeContext, project_id: str) -> AcademicProject:
    from app.academic.store import load_academic_project

    existing = load_academic_project(ctx, project_id)
    if existing is not None:
        if existing.project_id != project_id:
            raise StorageError("Métadonnées académiques incohérentes.")
        return existing
    meta = open_project(ctx, project_id)
    return AcademicProject(
        project_id=project_id,
        title=str(meta.get("name", "")),
        document_type="analysis",
    )


def _save_academic(ctx: RuntimeContext, project: AcademicProject) -> None:
    from app.academic.store import save_academic_project

    save_academic_project(ctx, project)


def attach_analysis(
    ctx: RuntimeContext,
    project_id: str,
    analysis_id: str,
    *,
    title: str | None = None,
) -> dict[str, Any]:
    """Rattache une analyse archivée au projet académique."""
    from app.academic.models import AnalysisLink

    project = _get_academic_or_default(ctx, project_id)
    if any(link.analysis_id == analysis_id for link in project.analyses):
        raise InvalidMethodInputError("Cette analyse est déjà rattachée au projet.")

    paths = _paths(ctx)
    try:
        with paths.open_project(project_id) as project_dir, project_dir.open_dir("analyses") as analyses_dir:
            with analyses_dir.open_read(f"{analysis_id}.json") as handle:
                handle.read(1)
    except StorageError as exc:
        raise InvalidMethodInputError("Analyse introuvable dans ce projet.") from exc

    order = max((link.order for link in project.analyses), default=-1) + 1
    project.analyses.append(
        AnalysisLink(analysis_id=analysis_id, title=title, order=order)
    )
    project.validate_links()
    _save_academic(ctx, project)
    return project.to_dict()


def update_analysis_link(
    ctx: RuntimeContext,
    project_id: str,
    analysis_id: str,
    *,
    title: str | None = None,
    included_in_report: bool | None = None,
    order: int | None = None,
) -> dict[str, Any]:
    """Met à jour le titre/ordre/inclusion d'une analyse rattachée."""
    project = _get_academic_or_default(ctx, project_id)
    for link in project.analyses:
        if link.analysis_id == analysis_id:
            if title is not None:
                link.title = title
            if included_in_report is not None:
                link.included_in_report = bool(included_in_report)
            if order is not None:
                if isinstance(order, bool) or not isinstance(order, int):
                    raise InvalidMethodInputError("order doit être un entier.")
                link.order = order
            project.validate_links()
            _save_academic(ctx, project)
            return project.to_dict()
    raise InvalidMethodInputError("Analyse non rattachée à ce projet.")


def detach_analysis(
    ctx: RuntimeContext,
    project_id: str,
    analysis_id: str,
) -> dict[str, Any]:
    """Exclut une analyse du projet académique (sans supprimer l'archive)."""
    project = _get_academic_or_default(ctx, project_id)
    before = len(project.analyses)
    project.analyses = [a for a in project.analyses if a.analysis_id != analysis_id]
    # Retire aussi les références d'interprétation orphelines ? non: validate will catch.
    # On supprime les interprétations liées à cette analyse pour garder cohérence.
    project.interpretations = [
        i for i in project.interpretations if i.analysis_id != analysis_id
    ]
    if len(project.analyses) == before:
        raise InvalidMethodInputError("Analyse non rattachée à ce projet.")
    project.validate_links()
    _save_academic(ctx, project)
    return project.to_dict()


def _read_runspec(ctx: RuntimeContext, project_id: str, analysis_id: str) -> dict[str, Any] | None:
    paths = _paths(ctx)
    try:
        with paths.open_project(project_id) as project_dir, project_dir.open_dir("analyses") as analyses_dir:
            with analyses_dir.open_read(f"{analysis_id}.run.json") as handle:
                raw = handle.read()
    except StorageError as exc:
        if isinstance(exc.__cause__, FileNotFoundError):
            return None
        # missing analyses dir or file
        msg = str(exc)
        if "analyses" in msg.lower() or isinstance(exc.__cause__, FileNotFoundError):
            return None
        raise
    try:
        data = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise StorageError("RunSpec illisible ou corrompu.") from exc
    if not isinstance(data, dict):
        raise StorageError("RunSpec invalide.")
    return data


def get_analysis_obsolescence_status(
    ctx: RuntimeContext,
    project_id: str,
    analysis_id: str,
    *,
    current_dataset_hash: str | None = None,
    current_transform_log_json: str | None = None,
) -> dict[str, Any]:
    """Retourne le statut d'obsolescence d'une analyse.

    - unknown: pas de RunSpec
    - stale: empreinte données ou transform_log différent du RunSpec
    - current: correspond
    """
    runspec = _read_runspec(ctx, project_id, analysis_id)
    if runspec is None:
        return {"analysis_id": analysis_id, "status": "unknown", "reason": "runspec_missing"}

    reasons: list[str] = []
    rs_hash = runspec.get("dataset_hash")
    if current_dataset_hash is not None and rs_hash != current_dataset_hash:
        reasons.append("dataset_hash_mismatch")
    rs_log = runspec.get("transform_log_json")
    if current_transform_log_json is not None and rs_log != current_transform_log_json:
        reasons.append("transform_log_mismatch")

    if reasons:
        return {"analysis_id": analysis_id, "status": "stale", "reason": ",".join(reasons)}
    return {"analysis_id": analysis_id, "status": "current", "reason": None}


def list_project_analysis_links(
    ctx: RuntimeContext,
    project_id: str,
    *,
    current_dataset_hash: str | None = None,
    current_transform_log_json: str | None = None,
) -> list[dict[str, Any]]:
    """Liste les analyses rattachées avec statut d'obsolescence."""
    project = _get_academic_or_default(ctx, project_id)
    items: list[dict[str, Any]] = []
    for link in sorted(project.analyses, key=lambda a: (a.order, a.analysis_id)):
        status = get_analysis_obsolescence_status(
            ctx,
            project_id,
            link.analysis_id,
            current_dataset_hash=current_dataset_hash,
            current_transform_log_json=current_transform_log_json,
        )
        items.append(
            {
                "analysis_id": link.analysis_id,
                "title": link.title,
                "included_in_report": link.included_in_report,
                "order": link.order,
                "objective_ids": list(link.objective_ids),
                "hypothesis_ids": list(link.hypothesis_ids),
                "status": status["status"],
                "status_reason": status["reason"],
            }
        )
    return items


# --- T34.4: CRUD académique ---


def get_academic_project(ctx: RuntimeContext, project_id: str) -> dict[str, Any]:
    """Retourne le projet académique (créé par défaut si absent)."""
    return _get_academic_or_default(ctx, project_id).to_dict()


def save_academic_project_dict(ctx: RuntimeContext, project_dict: dict[str, Any]) -> dict[str, Any]:
    """Valide et sauvegarde un projet académique complet."""
    project = AcademicProject.from_dict(project_dict)
    # S'assure que le projet V1 existe
    open_project(ctx, project.project_id)
    _save_academic(ctx, project)
    return project.to_dict()


def add_objective(
    ctx: RuntimeContext,
    project_id: str,
    *,
    objective_id: str,
    text: str,
    kind: str,
    parent_id: str | None = None,
) -> dict[str, Any]:
    from app.academic.models import ResearchObjective

    project = _get_academic_or_default(ctx, project_id)
    if any(o.objective_id == objective_id for o in project.objectives):
        raise InvalidMethodInputError("Identifiant d'objectif déjà utilisé.")
    project.objectives.append(
        ResearchObjective(objective_id=objective_id, text=text, kind=kind, parent_id=parent_id)  # type: ignore[arg-type]
    )
    project.validate_links()
    _save_academic(ctx, project)
    return project.to_dict()


def update_objective(
    ctx: RuntimeContext, project_id: str, objective_id: str, *, text: str | None = None, kind: str | None = None, parent_id: str | None = ...,  # type: ignore[assignment]
) -> dict[str, Any]:
    project = _get_academic_or_default(ctx, project_id)
    for obj in project.objectives:
        if obj.objective_id == objective_id:
            if text is not None:
                obj.text = text
            if kind is not None:
                if kind not in {"general", "specific"}:
                    raise InvalidMethodInputError("kind d'objectif invalide.")
                obj.kind = kind  # type: ignore[assignment]
            if parent_id is not ...:
                obj.parent_id = parent_id  # type: ignore[assignment]
            project.validate_links()
            _save_academic(ctx, project)
            return project.to_dict()
    raise InvalidMethodInputError("Objectif introuvable.")


def delete_objective(ctx: RuntimeContext, project_id: str, objective_id: str) -> dict[str, Any]:
    project = _get_academic_or_default(ctx, project_id)
    before = len(project.objectives)
    project.objectives = [o for o in project.objectives if o.objective_id != objective_id]
    if len(project.objectives) == before:
        raise InvalidMethodInputError("Objectif introuvable.")
    # nettoyer liens
    for h in project.hypotheses:
        if h.objective_id == objective_id:
            h.objective_id = None
    for a in project.analyses:
        a.objective_ids = [oid for oid in a.objective_ids if oid != objective_id]
    project.validate_links()
    _save_academic(ctx, project)
    return project.to_dict()


def add_hypothesis(
    ctx: RuntimeContext,
    project_id: str,
    *,
    hypothesis_id: str,
    text: str,
    objective_id: str | None = None,
    user_assessment: str = "not_assessed",
) -> dict[str, Any]:
    from app.academic.models import Hypothesis

    project = _get_academic_or_default(ctx, project_id)
    if any(h.hypothesis_id == hypothesis_id for h in project.hypotheses):
        raise InvalidMethodInputError("Identifiant d'hypothèse déjà utilisé.")
    project.hypotheses.append(
        Hypothesis(
            hypothesis_id=hypothesis_id,
            text=text,
            objective_id=objective_id,
            user_assessment=user_assessment,  # type: ignore[arg-type]
        )
    )
    project.validate_links()
    _save_academic(ctx, project)
    return project.to_dict()


def update_hypothesis(
    ctx: RuntimeContext,
    project_id: str,
    hypothesis_id: str,
    *,
    text: str | None = None,
    objective_id: str | None = ...,  # type: ignore[assignment]
    user_assessment: str | None = None,
) -> dict[str, Any]:
    project = _get_academic_or_default(ctx, project_id)
    for h in project.hypotheses:
        if h.hypothesis_id == hypothesis_id:
            if text is not None:
                h.text = text
            if objective_id is not ...:
                h.objective_id = objective_id  # type: ignore[assignment]
            if user_assessment is not None:
                allowed = {"not_assessed", "supported", "not_supported", "inconclusive"}
                if user_assessment not in allowed:
                    raise InvalidMethodInputError("user_assessment invalide.")
                h.user_assessment = user_assessment  # type: ignore[assignment]
            project.validate_links()
            _save_academic(ctx, project)
            return project.to_dict()
    raise InvalidMethodInputError("Hypothèse introuvable.")


def delete_hypothesis(ctx: RuntimeContext, project_id: str, hypothesis_id: str) -> dict[str, Any]:
    project = _get_academic_or_default(ctx, project_id)
    before = len(project.hypotheses)
    project.hypotheses = [h for h in project.hypotheses if h.hypothesis_id != hypothesis_id]
    if len(project.hypotheses) == before:
        raise InvalidMethodInputError("Hypothèse introuvable.")
    for a in project.analyses:
        a.hypothesis_ids = [hid for hid in a.hypothesis_ids if hid != hypothesis_id]
    project.validate_links()
    _save_academic(ctx, project)
    return project.to_dict()


def add_interpretation(
    ctx: RuntimeContext,
    project_id: str,
    *,
    interpretation_id: str,
    analysis_id: str,
    kind: str,
    text: str,
    origin: str = "user",
    validated_by_user: bool = False,
) -> dict[str, Any]:
    from app.academic.models import Interpretation

    project = _get_academic_or_default(ctx, project_id)
    if any(i.interpretation_id == interpretation_id for i in project.interpretations):
        raise InvalidMethodInputError("Identifiant d'interprétation déjà utilisé.")
    project.interpretations.append(
        Interpretation(
            interpretation_id=interpretation_id,
            analysis_id=analysis_id,
            kind=kind,  # type: ignore[arg-type]
            text=text,
            origin=origin,  # type: ignore[arg-type]
            validated_by_user=validated_by_user,
        )
    )
    project.validate_links()
    _save_academic(ctx, project)
    return project.to_dict()


def update_interpretation(
    ctx: RuntimeContext,
    project_id: str,
    interpretation_id: str,
    *,
    text: str | None = None,
    kind: str | None = None,
    validated_by_user: bool | None = None,
) -> dict[str, Any]:
    project = _get_academic_or_default(ctx, project_id)
    for it in project.interpretations:
        if it.interpretation_id == interpretation_id:
            if text is not None:
                it.text = text
            if kind is not None:
                allowed = {"observed", "statistical", "scientific", "limitation"}
                if kind not in allowed:
                    raise InvalidMethodInputError("kind d'interprétation invalide.")
                it.kind = kind  # type: ignore[assignment]
            if validated_by_user is not None:
                it.validated_by_user = bool(validated_by_user)
            project.validate_links()
            _save_academic(ctx, project)
            return project.to_dict()
    raise InvalidMethodInputError("Interprétation introuvable.")


def delete_interpretation(ctx: RuntimeContext, project_id: str, interpretation_id: str) -> dict[str, Any]:
    project = _get_academic_or_default(ctx, project_id)
    before = len(project.interpretations)
    project.interpretations = [i for i in project.interpretations if i.interpretation_id != interpretation_id]
    if len(project.interpretations) == before:
        raise InvalidMethodInputError("Interprétation introuvable.")
    _save_academic(ctx, project)
    return project.to_dict()


def link_analysis_to_objectives_hypotheses(
    ctx: RuntimeContext,
    project_id: str,
    analysis_id: str,
    *,
    objective_ids: list[str] | None = None,
    hypothesis_ids: list[str] | None = None,
) -> dict[str, Any]:
    project = _get_academic_or_default(ctx, project_id)
    for link in project.analyses:
        if link.analysis_id == analysis_id:
            if objective_ids is not None:
                link.objective_ids = list(objective_ids)
            if hypothesis_ids is not None:
                link.hypothesis_ids = list(hypothesis_ids)
            project.validate_links()
            _save_academic(ctx, project)
            return project.to_dict()
    raise InvalidMethodInputError("Analyse non rattachée à ce projet.")


# --- T34.5: export/import bundle ---


BUNDLE_MANIFEST = "statforge_bundle.json"
BUNDLE_FORMAT = "statforge_project_bundle"
BUNDLE_SCHEMA_VERSION = 1
_MAX_BUNDLE_FILES = 500
_MAX_BUNDLE_FILE_BYTES = 50 * 1024 * 1024  # 50 Mo par fichier
_MAX_BUNDLE_TOTAL_BYTES = 200 * 1024 * 1024  # 200 Mo total


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_safe_bundle_name(name: str) -> bool:
    if not name or not isinstance(name, str):
        return False
    if name.startswith("/") or name.startswith("\\"):
        return False
    if "\\" in name:
        return False
    norm = posixpath.normpath(name)
    if norm in {"", "."}:
        return False
    if norm == ".." or norm.startswith("../") or "/../" in f"/{norm}/":
        return False
    # only allow expected top-level paths
    allowed_roots = {"project.json", "academic.json", "analyses", "datasets", BUNDLE_MANIFEST}
    root = norm.split("/", 1)[0]
    return root in allowed_roots


def _zipinfo_is_symlink(info: zipfile.ZipInfo) -> bool:
    # Unix symlink mode in upper bits
    mode = (info.external_attr >> 16) & 0o170000
    return mode == stat.S_IFLNK


def is_project_imported(ctx: RuntimeContext, project_id: str) -> bool:
    meta = open_project(ctx, project_id)
    return bool(meta.get("imported", False))


def export_project_bundle(ctx: RuntimeContext, project_id: str, include_data: bool = False) -> bytes:
    """Exporte un projet en bundle ZIP (T34.5)."""
    if not isinstance(include_data, bool):
        raise InvalidMethodInputError("include_data doit être un booléen.")

    paths = _paths(ctx)
    files: list[tuple[str, bytes]] = []

    with paths.open_project(project_id) as project_dir:
        # project.json obligatoire
        with project_dir.open_read(PROJECT_FILE) as handle:
            files.append((PROJECT_FILE, handle.read()))

        try:
            with project_dir.open_read("academic.json") as handle:
                files.append(("academic.json", handle.read()))
        except StorageError:
            pass

        # analyses/
        try:
            with project_dir.open_dir("analyses") as analyses_dir:
                for name in sorted(analyses_dir.listdir()):
                    if not name.endswith(".json"):
                        continue
                    rel = f"analyses/{name}"
                    with analyses_dir.open_read(name) as handle:
                        files.append((rel, handle.read()))
        except StorageError:
            pass

        # datasets/ only when requested
        if include_data:
            try:
                with project_dir.open_dir("datasets") as datasets_dir:
                    for name in sorted(datasets_dir.listdir()):
                        # export raw/originals only as data files; skip hidden/temp
                        if name.startswith("."):
                            continue
                        rel = f"datasets/{name}"
                        with datasets_dir.open_read(name) as handle:
                            files.append((rel, handle.read()))
            except StorageError:
                pass

    # never include secrets/caches
    forbidden = {".env", ".env.local"}
    for rel, _ in files:
        base = posixpath.basename(rel)
        if base in forbidden or rel.endswith(".pyc") or "/__pycache__/" in f"/{rel}/":
            raise StorageError("Export refusé : fichier interdit détecté.")

    manifest = {
        "format": BUNDLE_FORMAT,
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "source_project_id": project_id,
        "exported_at": _now_iso(),
        "include_data": include_data,
        "app_version": "v3",
        "files": [
            {"path": rel, "sha256": _sha256_bytes(data), "size": len(data)}
            for rel, data in files
        ],
    }
    manifest_bytes = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")

    out = io.BytesIO()
    with zipfile.ZipFile(out, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(BUNDLE_MANIFEST, manifest_bytes)
        for rel, data in files:
            zf.writestr(rel, data)
    return out.getvalue()


def import_project_bundle(ctx: RuntimeContext, bundle_bytes: bytes) -> str:
    """Importe un bundle ZIP dans un nouveau projet (T34.5)."""
    if not isinstance(bundle_bytes, (bytes, bytearray)):
        raise InvalidMethodInputError("Le bundle doit être des bytes.")

    try:
        zf = zipfile.ZipFile(io.BytesIO(bundle_bytes))
    except (zipfile.BadZipFile, OSError) as exc:
        raise StorageError("Bundle ZIP invalide.") from exc

    with zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        if len(infos) > _MAX_BUNDLE_FILES:
            raise StorageError("Bundle refusé : trop de fichiers.")

        total = 0
        safe_members: list[tuple[zipfile.ZipInfo, str]] = []
        for info in infos:
            name = info.filename
            norm = posixpath.normpath(name)
            if not _is_safe_bundle_name(name) or not _is_safe_bundle_name(norm):
                raise StorageError(f"Bundle refusé : chemin non sûr ({name!r}).")
            if _zipinfo_is_symlink(info):
                raise StorageError("Bundle refusé : lien symbolique détecté.")
            if info.file_size > _MAX_BUNDLE_FILE_BYTES:
                raise StorageError("Bundle refusé : fichier trop volumineux.")
            total += int(info.file_size)
            if total > _MAX_BUNDLE_TOTAL_BYTES:
                raise StorageError("Bundle refusé : taille totale excessive.")
            safe_members.append((info, norm))

        names = {norm for _, norm in safe_members}
        if BUNDLE_MANIFEST not in names or PROJECT_FILE not in names:
            raise StorageError("Bundle invalide : manifeste ou project.json manquant.")

        manifest = json.loads(zf.read(BUNDLE_MANIFEST).decode("utf-8"))
        if not isinstance(manifest, dict) or manifest.get("format") != BUNDLE_FORMAT:
            raise StorageError("Bundle invalide : manifeste non reconnu.")
        if manifest.get("schema_version") != BUNDLE_SCHEMA_VERSION:
            raise SchemaVersionError("Version de bundle non supportée.")

        manifest_files = manifest.get("files", [])
        if not isinstance(manifest_files, list):
            raise StorageError("Bundle invalide : liste de fichiers manquante.")
        manifest_index = {}
        for item in manifest_files:
            if not isinstance(item, dict) or not isinstance(item.get("path"), str):
                raise StorageError("Bundle invalide : entrée manifeste invalide.")
            manifest_index[item["path"]] = item

        # Verify declared files exist and hashes match
        for _, norm in safe_members:
            if norm == BUNDLE_MANIFEST:
                continue
            if norm not in manifest_index:
                raise StorageError(f"Bundle invalide : fichier non déclaré ({norm}).")
            data = zf.read(norm)
            expected = manifest_index[norm].get("sha256")
            expected_size = manifest_index[norm].get("size")
            if expected != _sha256_bytes(data):
                raise StorageError(f"Bundle invalide : empreinte SHA-256 incorrecte ({norm}).")
            if expected_size != len(data):
                raise StorageError(f"Bundle invalide : taille incorrecte ({norm}).")

        # Read and validate project.json
        project_payload = json.loads(zf.read(PROJECT_FILE).decode("utf-8"))
        if not isinstance(project_payload, dict):
            raise StorageError("Bundle invalide : project.json invalide.")
        original_id = project_payload.get("project_id")
        if not isinstance(original_id, str) or not original_id.strip():
            raise StorageError("Bundle invalide : project_id manquant.")

        # Create new project
        name = str(project_payload.get("name") or "Projet importé")
        description = str(project_payload.get("description") or "")
        new_project_id = create_project(ctx, name=name, description=description, document_type="analysis")

        # Overwrite metadata as imported (keep new id/created_at)
        paths = _paths(ctx)
        with paths.open_project(new_project_id) as project_dir:
            now = _now_iso()
            meta = {
                "schema_version": PROJECT_SCHEMA_VERSION,
                "project_id": new_project_id,
                "name": name.strip() or "Projet importé",
                "description": description,
                "created_at": now,
                "updated_at": now,
                "imported": True,
                "imported_from": original_id,
                "imported_at": now,
            }
            _write_project(project_dir, meta)

            # Copy allowed files
            for _, norm in safe_members:
                if norm in {BUNDLE_MANIFEST, PROJECT_FILE}:
                    continue
                data = zf.read(norm)
                if norm == "academic.json":
                    # reset consent and mark imported context
                    try:
                        acad = AcademicProject.from_json(data.decode("utf-8"))
                        acad.project_id = new_project_id
                        acad.allow_remote_ai = False
                        acad.privacy_level = acad.privacy_level or "metadata_only"
                        data = acad.to_json().encode("utf-8")
                    except Exception as exc:
                        raise StorageError("Bundle invalide : academic.json invalide.") from exc
                    project_dir.write_atomic("academic.json", data, 0o600)
                    continue

                parts = norm.split("/")
                if parts[0] == "analyses" and len(parts) == 2:
                    with project_dir.open_dir("analyses", create=True) as analyses_dir:
                        analyses_dir.write_atomic(parts[1], data, 0o600)
                    continue
                if parts[0] == "datasets" and len(parts) == 2:
                    with project_dir.open_dir("datasets", create=True) as datasets_dir:
                        datasets_dir.write_atomic(parts[1], data, 0o600)
                    continue
                # ignore unexpected but safe-declared? none should pass _is_safe_bundle_name

        return new_project_id
