"""Service d'analyses V3 (T32.3, spec §7.2).

Exécution via le registre central, archivage au format V1 inchangé,
écriture adjacente d'un ``RunSpec`` versionné et comparaison de modèles.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import uuid
from dataclasses import dataclass
from datetime import UTC, date, datetime
from types import SimpleNamespace
from typing import Any

import pandas as pd

from app.agent.llm_provider import DeepSeekProvider, GeminiProvider, GroqProvider
from app.agent.orchestrator import execute_confirmed_action, propose_correction
from app.core.context import RuntimeContext
from app.core.io import read_versioned_json
from app.core.storage import SafeDir, StoragePaths
from app.errors import InvalidMethodInputError, StorageError
from app.planner.planner import (
    build_analysis_plan,
    needs_clarification,
    normalize_method_id,
)
from app.reproducibility.project import (
    AnalysisProject,
    build_project_from_analysis,
    save_analysis,
)
from app.reproducibility.project import (
    replay_analysis as replay_analysis_v1,
)
from app.results.archive import result_from_archive
from app.results.models import AnalysisResult
from app.services.projects import list_projects, open_project
from app.statistics.registry import get_method, list_methods
import importlib.util
import unicodedata

RUNSPEC_SCHEMA_VERSION = 1
REPLAY_SCHEMA_VERSION = 1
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
    dataset_name: str | None = None,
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
        dataset_name=dataset_name or result.dataset_id or "in_memory",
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


def _write_archive(
    ctx: RuntimeContext,
    project_id: str,
    df: pd.DataFrame,
    result: AnalysisResult,
    *,
    research_question: str,
    dataset_name: str | None,
    runspec: RunSpec | None,
) -> str:
    """Écrit l'archive V1 (et le RunSpec éventuel) via le stockage confiné."""
    analysis_id = uuid.uuid4().hex
    dataset_hash = runspec.dataset_hash if runspec is not None else _dataset_hash(df)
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
                research_question=research_question,
                dataset_hash=dataset_hash,
                df=df,
                analysis_id=analysis_id,
                dataset_name=dataset_name,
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
            if runspec is not None:
                analyses_dir.write_atomic(
                    runspec_json_name,
                    json.dumps(
                        runspec.to_dict(), ensure_ascii=False, indent=2
                    ).encode("utf-8"),
                    0o600,
                )
        except BaseException:
            if saved:
                try:
                    analyses_dir.remove_file(analysis_json_name)
                except StorageError:
                    pass
            if runspec is not None:
                try:
                    analyses_dir.remove_file(runspec_json_name)
                except StorageError:
                    pass
            raise
    return analysis_id


def _execute_and_archive(
    ctx: RuntimeContext,
    project_id: str,
    df: pd.DataFrame,
    method_id: str,
    params: dict[str, Any],
    *,
    research_question: str | None = None,
    dataset_name: str | None = None,
) -> tuple[str, AnalysisResult]:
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

    runspec = RunSpec(
        method_id=method_id,
        params=normalized_params,
        dataset_hash=_dataset_hash(df),
        transform_log_json=None,
        schema_version=RUNSPEC_SCHEMA_VERSION,
    )
    analysis_id = _write_archive(
        ctx,
        project_id,
        df,
        result,
        research_question=(
            research_question
            if research_question is not None
            else str(project_metadata.get("name", ""))
        ),
        dataset_name=dataset_name,
        runspec=runspec,
    )
    return analysis_id, result


def run_analysis(
    ctx: RuntimeContext,
    project_id: str,
    df: pd.DataFrame,
    method_id: str,
    params: dict[str, Any],
) -> tuple[str, AnalysisResult]:
    """Exécute une méthode via le registre, archive le résultat et son RunSpec."""
    return _execute_and_archive(ctx, project_id, df, method_id, params)


def archive_analysis_result(
    ctx: RuntimeContext,
    project_id: str,
    df: pd.DataFrame,
    result: AnalysisResult,
    research_question: str = "",
    dataset_name: str | None = None,
) -> str:
    """Archive un ``AnalysisResult`` déjà calculé (ex. résultat corrigé UI)."""
    if not isinstance(df, pd.DataFrame):
        raise InvalidMethodInputError("'df' doit être un DataFrame pandas.")
    if not isinstance(result, AnalysisResult):
        raise InvalidMethodInputError(
            "Le résultat à archiver doit être un AnalysisResult."
        )
    return _write_archive(
        ctx,
        project_id,
        df,
        result,
        research_question=research_question,
        dataset_name=dataset_name,
        runspec=None,
    )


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
            if not name.endswith(".json") or name.endswith(
                (".run.json", ".replay.json")
            ):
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
            replay_name = f"{analysis_id}.replay.json"
            replay_count = 0
            status = "success"
            last_replayed_at: str | None = None
            if replay_name in names_set:
                replay_data = read_versioned_json(
                    analyses_dir, replay_name, REPLAY_SCHEMA_VERSION
                )
                raw_count = replay_data.get("replay_count", 0)
                if isinstance(raw_count, bool) or not isinstance(raw_count, int):
                    raise StorageError("État de rejeu d'analyse invalide.")
                replay_count = raw_count
                status = str(replay_data.get("status", "replayed"))
                last_replayed_at = (
                    str(replay_data["last_replayed_at"])
                    if replay_data.get("last_replayed_at") is not None
                    else None
                )
            analyses.append(
                {
                    "analysis_id": analysis_id,
                    "method": data.get("method") or data.get("proposed_method"),
                    "method_id": runspec.method_id if runspec else None,
                    "created_at": data.get("created_at"),
                    "timestamp": data.get("created_at"),
                    "dataset_name": data.get("dataset_name"),
                    "dataset_hash": data.get("dataset_hash"),
                    "research_question": data.get("research_question"),
                    "sample_size": data.get("sample_size"),
                    "has_run_spec": runspec is not None,
                    "replay_count": replay_count,
                    "status": status,
                    "last_replayed_at": last_replayed_at,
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


def _build_llm_provider(provider_name: str, api_key: str | None = None) -> Any:
    name = (provider_name or "").strip().lower()
    if name == "gemini":
        key = (
            api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
        )
        if not key:
            raise InvalidMethodInputError(
                "Clé API Gemini non configurée. Définissez la variable "
                "GEMINI_API_KEY (ou GOOGLE_API_KEY)."
            )
        return GeminiProvider(api_key=key)
    if name == "deepseek":
        key = api_key or os.environ.get("DEEPSEEK_API_KEY")
        if not key:
            raise InvalidMethodInputError(
                "Clé API DeepSeek non configurée. Définissez la variable "
                "DEEPSEEK_API_KEY."
            )
        return DeepSeekProvider(api_key=key)
    key = api_key or os.environ.get("GROQ_API_KEY")
    if not key:
        raise InvalidMethodInputError(
            "Clé API Groq non configurée. Définissez la variable GROQ_API_KEY."
        )
    return GroqProvider(api_key=key)


def generate_analysis_plan(
    ctx: RuntimeContext,
    question: str,
    data_dictionary: Any,
    provider_name: str = "Groq",
    api_key: str | None = None,
) -> Any:
    """Génère un plan d'analyse via le planner et le fournisseur LLM choisi."""
    if not isinstance(question, str) or not question.strip():
        raise InvalidMethodInputError("Veuillez d'abord poser une question.")
    llm = _build_llm_provider(provider_name, api_key)
    return build_analysis_plan(
        question=question,
        data_dictionary=data_dictionary,
        llm=llm,
    )


def plan_needs_clarification(ctx: RuntimeContext, plan: Any) -> bool:
    """Indique si le plan nécessite une clarification utilisateur."""
    return needs_clarification(plan)


_EXTRA_PACKAGES = {
    "survival": "lifelines",
    "timeseries": "arch",
    "multivariate": "factor_analyzer",
    "embedding": "umap",
    "econometrics": "linearmodels",
    "causal": "networkx",
    "ml": "shap",
    "reporting": "weasyprint",
}


def _extra_installed(extra: str | None) -> bool:
    if extra is None:
        return True
    pkg = _EXTRA_PACKAGES.get(extra)
    if pkg is None:
        return True
    return importlib.util.find_spec(pkg) is not None


def _normalize_text(value: str) -> str:
    nfkd = unicodedata.normalize("NFKD", value)
    return "".join(c for c in nfkd if not unicodedata.combining(c)).lower()


def _install_command(extra: str | None) -> str | None:
    if not extra:
        return None
    return f"uv sync --extra {extra}"


def list_methods_summary(ctx: RuntimeContext) -> list[dict[str, str]]:
    """Retourne le catalogue compact des méthodes pour l'UI."""
    return [
        {
            "method_id": spec.method_id,
            "label_fr": spec.label_fr,
            "family": spec.family,
        }
        for spec in list_methods()
    ]


def search_methods_catalog(
    ctx: RuntimeContext,
    query: str = "",
    family: str | None = None,
    data_dictionary: Any | None = None,
    compatible_only: bool = False,
) -> list[dict[str, Any]]:
    """Recherche les méthodes pour l'UI (T33.5).

    - Recherche insensible aux accents sur method_id, label_fr, famille.
    - Compatibilité réutilisant get_method_catalog quand un dictionnaire est fourni.
    - Méthodes indisponibles marquées avec commande d'installation.
    """
    from app.agent.catalog import get_method_catalog

    q = _normalize_text(query.strip())
    family_filter = (family or "").strip()

    compatible_ids: set[str] | None = None
    if data_dictionary is not None:
        compatible_ids = {
            str(m["method_id"])
            for m in get_method_catalog(data_dictionary=data_dictionary)
        }

    items: list[dict[str, Any]] = []
    for spec in list_methods():
        if family_filter and family_filter != "Toutes" and spec.family != family_filter:
            continue
        haystack = " ".join(
            _normalize_text(x) for x in (spec.method_id, spec.label_fr, spec.family)
        )
        if q and q not in haystack:
            continue
        available = _extra_installed(spec.extra)
        compatible = compatible_ids is None or spec.method_id in compatible_ids
        if compatible_only and compatible_ids is not None and not compatible:
            continue
        items.append(
            {
                "method_id": spec.method_id,
                "label_fr": spec.label_fr,
                "family": spec.family,
                "extra": spec.extra,
                "available": available,
                "compatible": compatible,
                "install_command": _install_command(spec.extra) if not available else None,
            }
        )

    items.sort(
        key=lambda x: (not x["compatible"], not x["available"], x["family"], x["method_id"])
    )
    return items


def _build_params_from_plan(method_id: str, plan: Any) -> dict[str, Any]:
    """Construit les paramètres d'appel à partir d'un AnalysisPlan.

    Mapping basé sur la signature réelle de la méthode du registre.
    """
    outcome = str(getattr(plan, "outcome_variable", "") or "")
    predictors = [str(p) for p in (getattr(plan, "predictor_variables", []) or [])]
    reference_category = getattr(plan, "reference_category", None)

    try:
        _spec, func = get_method(method_id)
    except KeyError as exc:
        raise InvalidMethodInputError(
            f"Méthode inconnue dans le registre : {method_id!r}."
        ) from exc

    signature = inspect.signature(func)
    accepted = {
        name
        for name, p in signature.parameters.items()
        if name != "df"
        and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    }

    candidates: dict[str, Any] = {}

    if "outcome" in accepted:
        candidates["outcome"] = outcome
    if "predictors" in accepted:
        candidates["predictors"] = predictors
    if "group" in accepted and predictors:
        candidates["group"] = predictors[0]
    if "var1" in accepted and "var2" in accepted:
        if outcome and predictors:
            candidates["var1"] = outcome
            candidates["var2"] = predictors[0]
        elif len(predictors) >= 2:
            candidates["var1"] = predictors[0]
            candidates["var2"] = predictors[1]
    if "variables" in accepted:
        vars_list = [v for v in [outcome, *predictors] if v]
        seen: set[str] = set()
        deduped: list[str] = []
        for v in vars_list:
            if v not in seen:
                seen.add(v)
                deduped.append(v)
        candidates["variables"] = deduped
    if "columns" in accepted:
        cols = [v for v in [outcome, *predictors] if v]
        candidates["columns"] = cols or None
    if "column" in accepted:
        candidates["column"] = outcome or (predictors[0] if predictors else "")
    if "x" in accepted and "y" in accepted:
        if outcome and predictors:
            candidates["x"] = outcome
            candidates["y"] = predictors[0]
        elif len(predictors) >= 2:
            candidates["x"] = predictors[0]
            candidates["y"] = predictors[1]
    if "controls" in accepted:
        candidates["controls"] = predictors[1:] if len(predictors) > 1 else []
    if "reference_category" in accepted and reference_category:
        candidates["reference_category"] = reference_category

    params = {k: v for k, v in candidates.items() if k in accepted}

    missing_required: list[str] = []
    for name, parameter in signature.parameters.items():
        if name == "df":
            continue
        if parameter.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        if parameter.default is inspect.Parameter.empty and name not in params:
            missing_required.append(name)
    if missing_required:
        raise InvalidMethodInputError(
            f"Paramètres manquants pour la méthode '{method_id}' : "
            f"{', '.join(missing_required)}. "
            "Vérifiez la question/les variables sélectionnées."
        )
    return params


def execute_analysis(
    ctx: RuntimeContext,
    project_id: str,
    df: pd.DataFrame,
    plan: Any,
    research_question: str | None = None,
    dataset_name: str | None = None,
) -> tuple[str, AnalysisResult]:
    """Exécute le plan via le service d'analyses (registre central)."""
    method_id = normalize_method_id(str(getattr(plan, "proposed_method", "") or ""))
    if not method_id:
        raise InvalidMethodInputError("Méthode proposée absente du plan.")
    params = _build_params_from_plan(method_id, plan)

    return _execute_and_archive(
        ctx,
        project_id,
        df,
        method_id,
        params,
        research_question=research_question,
        dataset_name=dataset_name,
    )


def propose_analysis_correction(
    ctx: RuntimeContext,
    diagnostics: list[Any],
    plan: Any,
) -> dict[str, Any] | None:
    """Propose une correction après diagnostic (confirmation humaine requise)."""
    return propose_correction(diagnostics=diagnostics, plan=plan)


def apply_analysis_correction(
    ctx: RuntimeContext,
    df: pd.DataFrame,
    data_dictionary: Any,
    action: dict[str, Any],
    confirmed: bool = False,
) -> AnalysisResult:
    """Applique une correction confirmée via l'orchestrateur."""
    return execute_confirmed_action(
        action=action,
        df=df,
        data_dictionary=data_dictionary,
        confirmed=confirmed,
    )


def load_analysis_result(
    ctx: RuntimeContext,
    project_id: str,
    analysis_id: str,
) -> AnalysisResult:
    """Charge une analyse archivée sous forme d'``AnalysisResult``."""
    return result_from_archive(load_result(ctx, project_id, analysis_id))


def list_all_analyses(ctx: RuntimeContext) -> list[dict[str, Any]]:
    """Liste toutes les analyses archivées de tous les projets de l'utilisateur."""
    entries: list[dict[str, Any]] = []
    for project in list_projects(ctx):
        project_id = str(project["project_id"])
        for analysis in list_analyses(ctx, project_id):
            entries.append(
                {
                    **analysis,
                    "project_id": project_id,
                    "project_name": project.get("name", ""),
                }
            )
    entries.sort(
        key=lambda item: (str(item.get("created_at") or ""), item["analysis_id"]),
        reverse=True,
    )
    return entries


def get_analysis_history(ctx: RuntimeContext) -> dict[str, Any]:
    """Retourne l'historique des analyses et ses statistiques d'affichage."""
    entries = list_all_analyses(ctx)
    by_method: dict[str, int] = {}
    for entry in entries:
        method = str(entry.get("method") or "unknown")
        by_method[method] = by_method.get(method, 0) + 1
    total_replays = sum(int(entry.get("replay_count", 0)) for entry in entries)
    return {
        "entries": entries,
        "stats": {
            "total_analyses": len(entries),
            "by_method": by_method,
            "total_replays": total_replays,
        },
    }


def get_analysis_replay_state(
    ctx: RuntimeContext,
    project_id: str,
    analysis_id: str,
) -> dict[str, Any]:
    """Retourne l'état de rejeu persisté d'une analyse archivée."""
    _validate_analysis_id(analysis_id)
    paths = StoragePaths(ctx)
    analyses_dir = _project_analyses_dir(paths, project_id, create=False)
    if analyses_dir is None:
        raise StorageError("Analyse introuvable.")
    with analyses_dir:
        names = analyses_dir.listdir()
        if f"{analysis_id}.json" not in names:
            raise StorageError("Analyse introuvable.")
        replay_name = f"{analysis_id}.replay.json"
        if replay_name not in names:
            return {
                "replay_count": 0,
                "status": "success",
                "last_replayed_at": None,
            }
        data = read_versioned_json(
            analyses_dir, replay_name, REPLAY_SCHEMA_VERSION
        )
    raw_count = data.get("replay_count", 0)
    if isinstance(raw_count, bool) or not isinstance(raw_count, int):
        raise StorageError("État de rejeu d'analyse invalide.")
    return {
        "replay_count": raw_count,
        "status": str(data.get("status", "replayed")),
        "last_replayed_at": (
            str(data["last_replayed_at"])
            if data.get("last_replayed_at") is not None
            else None
        ),
    }


def _record_replay(
    ctx: RuntimeContext,
    project_id: str,
    analysis_id: str,
    previous: dict[str, Any],
) -> dict[str, Any]:
    paths = StoragePaths(ctx)
    analyses_dir = _project_analyses_dir(paths, project_id, create=False)
    if analyses_dir is None:
        raise StorageError("Analyse introuvable.")
    new_state = {
        "replay_count": int(previous.get("replay_count", 0)) + 1,
        "status": "replayed",
        "last_replayed_at": datetime.now(UTC).isoformat(),
    }
    payload = {
        "schema_version": REPLAY_SCHEMA_VERSION,
        **new_state,
    }
    with analyses_dir:
        analyses_dir.write_atomic(
            f"{analysis_id}.replay.json",
            json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8"),
            0o600,
        )
    return new_state


def replay_analysis(
    ctx: RuntimeContext,
    project_id: str,
    analysis_id: str,
    df: pd.DataFrame,
) -> AnalysisResult:
    """Rejoue une analyse archivée via son RunSpec ou son archive V1.

    Le compteur de rejeu persistant de l'analyse est incrémenté en cas de succès.
    """
    if not isinstance(df, pd.DataFrame):
        raise InvalidMethodInputError("'df' doit être un DataFrame pandas.")
    from app.services.projects import is_project_imported

    if is_project_imported(ctx, project_id):
        raise InvalidMethodInputError(
            "Le rejeu est refusé pour un projet importé (provenance non garantie)."
        )
    previous_state = get_analysis_replay_state(ctx, project_id, analysis_id)
    runspec = load_run_spec(ctx, project_id, analysis_id)
    if runspec is not None:
        func, normalized_params, has_df = _validate_method_params(
            runspec.method_id, runspec.params
        )
        call_kwargs: dict[str, Any] = dict(normalized_params)
        if has_df:
            call_kwargs["df"] = df
        result = func(**call_kwargs)
        if not isinstance(result, AnalysisResult):
            raise StorageError("Le rejeu n'a pas produit un AnalysisResult.")
    else:
        archived = load_result(ctx, project_id, analysis_id)
        try:
            project = AnalysisProject.from_dict(archived)
        except (KeyError, TypeError) as exc:
            raise StorageError(
                "Archive d'analyse incompatible avec le rejeu."
            ) from exc
        result = replay_analysis_v1(project, df)
    _record_replay(ctx, project_id, analysis_id, previous_state)
    return result


def export_analysis_json(
    ctx: RuntimeContext,
    project_id: str,
    analysis_id: str,
) -> str:
    """Retourne le JSON archivé (format V1) d'une analyse pour téléchargement."""
    return json.dumps(
        load_result(ctx, project_id, analysis_id),
        ensure_ascii=False,
        indent=2,
    )
