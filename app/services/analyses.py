"""Service d'analyses V3 (T32.3, spec §7.2).

Exécution via le registre central, archivage au format V1 inchangé,
écriture adjacente d'un ``RunSpec`` versionné et comparaison de modèles.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import re
import uuid
from dataclasses import dataclass
from datetime import date, datetime
from types import SimpleNamespace
from typing import Any

import pandas as pd

from app.core.context import RuntimeContext
from app.core.io import read_versioned_json
from app.core.storage import SafeDir, StoragePaths
from app.errors import InvalidMethodInputError, StorageError
from app.reproducibility.project import (
    AnalysisProject,
    build_project_from_analysis,
    save_analysis,
)
from app.results.archive import result_from_archive
from app.results.models import AnalysisResult
from app.services.projects import open_project
from app.statistics.registry import get_method

RUNSPEC_SCHEMA_VERSION = 1
_ANALYSIS_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


@dataclass(frozen=True)
class RunSpec:
    """Description rejouable d'une exécution, sans code."""

    method_id: str
    params: dict[str, Any]
    dataset_hash: str
    transform_log_json: str | None
    schema_version: int = 1

    def to_dict(self) -> dict[str, Any]:
        """Représentation JSON stable du RunSpec."""
        return {
            "schema_version": self.schema_version,
            "method_id": self.method_id,
            "params": self.params,
            "dataset_hash": self.dataset_hash,
            "transform_log_json": self.transform_log_json,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunSpec:
        """Reconstruit un RunSpec depuis un dictionnaire versionné."""
        return cls(
            method_id=str(data["method_id"]),
            params=dict(data["params"]),
            dataset_hash=str(data["dataset_hash"]),
            transform_log_json=(
                str(data["transform_log_json"])
                if data.get("transform_log_json") is not None
                else None
            ),
            schema_version=int(data["schema_version"]),
        )


def _validate_analysis_id(analysis_id: str) -> str:
    if not isinstance(analysis_id, str) or not _ANALYSIS_ID_RE.fullmatch(analysis_id):
        raise StorageError("analysis_id invalide.")
    return analysis_id


def _project_analyses_dir(
    paths: StoragePaths,
    project_id: str,
    *,
    create: bool,
) -> SafeDir | None:
    with paths.open_project(project_id) as project_dir:
        try:
            return project_dir.open_dir("analyses", create=create)
        except StorageError as exc:
            if isinstance(exc.__cause__, FileNotFoundError):
                return None
            raise


def _dataset_hash(df: pd.DataFrame) -> str:
    payload = df.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _validate_method_params(
    method_id: str,
    params: Any,
) -> tuple[Any, dict[str, Any], bool]:
    """Valide ``params`` contre la signature de la méthode du registre."""
    if not isinstance(method_id, str) or not method_id:
        raise InvalidMethodInputError("method_id invalide.")
    try:
        _spec, func = get_method(method_id)
    except KeyError as exc:
        raise InvalidMethodInputError(
            f"Méthode inconnue dans le registre : {method_id!r}."
        ) from exc
    if not isinstance(params, dict):
        raise InvalidMethodInputError("'params' doit être un dictionnaire.")

    signature = inspect.signature(func)
    has_df = "df" in signature.parameters
    allowed: set[str] = set()
    required: list[str] = []
    for name, parameter in signature.parameters.items():
        if name == "df":
            continue
        if parameter.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        allowed.add(name)
        if parameter.default is inspect.Parameter.empty:
            required.append(name)

    unknown = sorted(set(params) - allowed)
    if unknown:
        raise InvalidMethodInputError(
            f"Paramètres inconnus pour la méthode '{method_id}' : "
            f"{', '.join(unknown)}."
        )
    missing = [name for name in required if name not in params]
    if missing:
        raise InvalidMethodInputError(
            f"Paramètres manquants pour la méthode '{method_id}' : "
            f"{', '.join(missing)}."
        )
    try:
        json.dumps(params, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        raise InvalidMethodInputError(
            "Les paramètres doivent être sérialisables en JSON."
        ) from exc
    # Copie JSON pour que le RunSpec ne partage aucune référence mutable.
    normalized_params = json.loads(json.dumps(params, ensure_ascii=False))
    return func, normalized_params, has_df


def _json_compatible(value: Any) -> Any:
    """Convertit récursivement les valeurs V2 en types JSON standards."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_compatible(item) for item in value]
    item_method = getattr(value, "item", None)
    if callable(item_method):
        try:
            return _json_compatible(item_method())
        except (TypeError, ValueError):
            pass
    return str(value)


def _infer_plan_fields(
    variables: dict[str, Any],
) -> tuple[str, list[str]]:
    """Extrait outcome et prédicteurs des métadonnées de variables V1/V2."""
    outcome = ""
    predictors: list[str] = []
    for key, info in variables.items():
        if not isinstance(info, dict):
            continue
        role = info.get("role")
        name = str(info.get("name", key))
        if role in {"outcome", "response", "dependent"} and not outcome:
            outcome = name
        elif role == "predictor":
            predictors.append(name)
    return outcome, predictors


def _build_archive_project(
    result: AnalysisResult,
    research_question: str,
    dataset_hash: str,
    df: pd.DataFrame,
    analysis_id: str,
) -> AnalysisProject:
    """Construit un AnalysisProject V1 robuste, sans modifier son format."""
    outcome, predictors = _infer_plan_fields(result.variables)
    plan = SimpleNamespace(
        proposed_method=result.method,
        outcome_variable=outcome,
        predictor_variables=predictors,
        reference_category=None,
        study_design="",
        confidence="unknown",
        rationale="",
        assumptions_to_check=[],
    )
    project = build_project_from_analysis(
        result=result,
        research_question=research_question,
        dataset_name=result.dataset_id or "in_memory",
        dataset_hash=dataset_hash,
        dataset_rows=len(df),
        dataset_columns=len(df.columns),
        plan=plan,
        project_id=analysis_id,
    )
    # Le format V1 reste identique ; seules les valeurs sont normalisées en
    # JSON standard (Timestamp, scalaires numpy, etc.) pour save_analysis.
    sanitized = _json_compatible(project.to_dict())
    return AnalysisProject.from_dict(sanitized)


def run_analysis(
    ctx: RuntimeContext,
    project_id: str,
    df: pd.DataFrame,
    method_id: str,
    params: dict[str, Any],
) -> tuple[str, AnalysisResult]:
    """Exécute une méthode via le registre, archive le résultat et son RunSpec."""
    if not isinstance(df, pd.DataFrame):
        raise InvalidMethodInputError("'df' doit être un DataFrame pandas.")
    project_metadata = open_project(ctx, project_id)
    func, normalized_params, has_df = _validate_method_params(method_id, params)

    call_kwargs: dict[str, Any] = dict(normalized_params)
    if has_df:
        call_kwargs["df"] = df
    result = func(**call_kwargs)
    if not isinstance(result, AnalysisResult):
        raise InvalidMethodInputError(
            f"La méthode '{method_id}' n'a pas produit un AnalysisResult."
        )

    analysis_id = uuid.uuid4().hex
    runspec = RunSpec(
        method_id=method_id,
        params=normalized_params,
        dataset_hash=_dataset_hash(df),
        transform_log_json=None,
        schema_version=RUNSPEC_SCHEMA_VERSION,
    )

    paths = StoragePaths(ctx)
    analyses_dir = _project_analyses_dir(paths, project_id, create=True)
    if analyses_dir is None:
        raise StorageError("Impossible d'ouvrir le dossier des analyses.")

    analysis_json_name = f"{analysis_id}.json"
    runspec_json_name = f"{analysis_id}.run.json"
    saved = False
    with analyses_dir:
        try:
            project = _build_archive_project(
                result=result,
                research_question=str(project_metadata.get("name", "")),
                dataset_hash=runspec.dataset_hash,
                df=df,
                analysis_id=analysis_id,
            )
            # Limite documentée §7.1 : save_analysis reçoit un Path.
            paths.verify_tree(project_id)
            analyses_path = paths.project_dir(project_id) / "analyses"
            save_analysis(project, output_dir=str(analyses_path))
            saved = True

            # Repasse par SafeDir pour les permissions 0600 et vérifier
            # que le contenu produit par save_analysis (format V1) est intact.
            with analyses_dir.open_read(analysis_json_name) as handle:
                v1_payload = handle.read()
            analyses_dir.write_atomic(analysis_json_name, v1_payload, 0o600)
            analyses_dir.write_atomic(
                runspec_json_name,
                json.dumps(runspec.to_dict(), ensure_ascii=False, indent=2).encode(
                    "utf-8"
                ),
                0o600,
            )
        except BaseException:
            if saved:
                try:
                    analyses_dir.remove_file(analysis_json_name)
                except StorageError:
                    pass
            try:
                analyses_dir.remove_file(runspec_json_name)
            except StorageError:
                pass
            raise

    return analysis_id, result


def _read_json_file(directory: SafeDir, name: str) -> dict[str, Any]:
    try:
        with directory.open_read(name) as handle:
            raw = handle.read()
    except StorageError as exc:
        if isinstance(exc.__cause__, FileNotFoundError):
            raise StorageError("Analyse introuvable.") from exc
        raise
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise StorageError("Archive d'analyse illisible ou corrompue.") from exc
    if not isinstance(data, dict):
        raise StorageError("Archive d'analyse invalide.")
    return data


def load_result(
    ctx: RuntimeContext,
    project_id: str,
    analysis_id: str,
) -> dict[str, Any]:
    """Retourne le JSON archivé (format V1 inchangé) d'une analyse."""
    _validate_analysis_id(analysis_id)
    paths = StoragePaths(ctx)
    analyses_dir = _project_analyses_dir(paths, project_id, create=False)
    if analyses_dir is None:
        raise StorageError("Analyse introuvable.")
    with analyses_dir:
        return _read_json_file(analyses_dir, f"{analysis_id}.json")


def load_run_spec(
    ctx: RuntimeContext,
    project_id: str,
    analysis_id: str,
) -> RunSpec | None:
    """Retourne le RunSpec d'une analyse, ou None pour une archive V1 ancienne."""
    _validate_analysis_id(analysis_id)
    paths = StoragePaths(ctx)
    analyses_dir = _project_analyses_dir(paths, project_id, create=False)
    if analyses_dir is None:
        return None
    runspec_name = f"{analysis_id}.run.json"
    with analyses_dir:
        if runspec_name not in analyses_dir.listdir():
            return None
        data = read_versioned_json(
            analyses_dir, runspec_name, RUNSPEC_SCHEMA_VERSION
        )
        try:
            return RunSpec.from_dict(data)
        except (KeyError, TypeError, ValueError) as exc:
            raise StorageError("RunSpec d'analyse invalide.") from exc


def list_analyses(
    ctx: RuntimeContext,
    project_id: str,
) -> list[dict[str, Any]]:
    """Liste les analyses archivées d'un projet, anciennes sans RunSpec incluses."""
    paths = StoragePaths(ctx)
    open_project(ctx, project_id)
    analyses_dir = _project_analyses_dir(paths, project_id, create=False)
    if analyses_dir is None:
        return []

    analyses: list[dict[str, Any]] = []
    with analyses_dir:
        names = analyses_dir.listdir()
        names_set = set(names)
        for name in names:
            if not name.endswith(".json") or name.endswith(".run.json"):
                continue
            analysis_id = name[:-5]
            if not _ANALYSIS_ID_RE.fullmatch(analysis_id):
                continue
            data = _read_json_file(analyses_dir, name)
            runspec_name = f"{analysis_id}.run.json"
            has_runspec = runspec_name in names_set
            runspec: RunSpec | None = None
            if has_runspec:
                runspec_data = read_versioned_json(
                    analyses_dir, runspec_name, RUNSPEC_SCHEMA_VERSION
                )
                try:
                    runspec = RunSpec.from_dict(runspec_data)
                except (KeyError, TypeError, ValueError) as exc:
                    raise StorageError("RunSpec d'analyse invalide.") from exc
            analyses.append(
                {
                    "analysis_id": analysis_id,
                    "method": data.get("method") or data.get("proposed_method"),
                    "method_id": runspec.method_id if runspec else None,
                    "created_at": data.get("created_at"),
                    "dataset_name": data.get("dataset_name"),
                    "sample_size": data.get("sample_size"),
                    "has_run_spec": runspec is not None,
                }
            )
    analyses.sort(key=lambda item: (str(item.get("created_at") or ""), item["analysis_id"]))
    return analyses


_RESPONSE_ROLES = {
    "outcome",
    "response",
    "dependent",
    "target",
    "duration",
    "event",
    "value",
}
_RESPONSE_KEYS = {
    "outcome",
    "response",
    "dependent",
    "target",
    "duration",
    "event",
    "value",
    "column",
    "var1",
    "var2",
    "variables",
    "columns",
}


def _add_response_value(names: set[str], value: Any) -> None:
    if isinstance(value, (list, tuple)):
        for item in value:
            _add_response_value(names, item)
    elif isinstance(value, dict):
        for key in value:
            names.add(str(key))
    elif value is not None:
        names.add(str(value))


def _outcome_names(result: AnalysisResult) -> tuple[str, ...]:
    outcomes: set[str] = set()
    for key, info in result.variables.items():
        if isinstance(info, dict) and isinstance(info.get("role"), str):
            if info["role"] in _RESPONSE_ROLES:
                outcomes.add(str(info.get("name", key)))
            continue
        if str(key) in _RESPONSE_KEYS:
            _add_response_value(outcomes, info)
    return tuple(sorted(outcomes))


def compare_analyses(
    ctx: RuntimeContext,
    project_id: str,
    analysis_ids: list[str],
) -> dict[str, Any]:
    """Compare plusieurs analyses via ``compare_models`` (V1) après contrôles."""
    if not isinstance(analysis_ids, list) or len(analysis_ids) < 2:
        raise InvalidMethodInputError(
            "Au moins deux analyses sont nécessaires pour une comparaison."
        )

    results: list[AnalysisResult] = []
    for analysis_id in analysis_ids:
        archived = load_result(ctx, project_id, analysis_id)
        results.append(result_from_archive(archived))

    families: set[str] = set()
    for result in results:
        try:
            spec, _func = get_method(result.method)
        except KeyError as exc:
            raise InvalidMethodInputError(
                f"Méthode archivée inconnue du registre : {result.method!r}."
            ) from exc
        families.add(spec.family)
    if len(families) > 1:
        raise InvalidMethodInputError(
            "Impossible de comparer des méthodes de familles différentes : "
            f"{', '.join(sorted(families))}."
        )

    reference_outcome = _outcome_names(results[0])
    if any(_outcome_names(result) != reference_outcome for result in results[1:]):
        raise InvalidMethodInputError(
            "Impossible de comparer des analyses dont les variables réponses diffèrent."
        )

    reference_n = results[0].sample_size
    if any(result.sample_size != reference_n for result in results[1:]):
        raise InvalidMethodInputError(
            "Impossible de comparer des analyses dont les effectifs diffèrent."
        )

    try:
        _compare_spec, compare_func = get_method("compare_models")
    except KeyError as exc:
        raise InvalidMethodInputError(
            "La fonction de comparaison compare_models est indisponible."
        ) from exc
    try:
        comparison = compare_func(results=results)
    except ValueError as exc:
        raise InvalidMethodInputError(str(exc)) from exc
    if not isinstance(comparison, dict):
        raise StorageError("Résultat de comparaison invalide.")
    return comparison
