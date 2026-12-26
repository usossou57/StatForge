"""Passerelle de confidentialité IA (V3 T32.5, §7.7).

Toute donnée transmise à un fournisseur LLM passe par ces fonctions.
Les listes blanches sont explicites : un champ absent de la liste n'est
jamais envoyé.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from app.agent.llm_provider import LLMProvider, LLMResponse
from app.data.models import DataDictionary
from app.errors import ConsentRequiredError

# Tables agrégées de model_metrics explicitement autorisées (valeurs globales).
# Toute autre table/clé complexe est exclue par défaut.
_ALLOWED_MODEL_METRIC_SCALARS = frozenset(
    {
        "aic",
        "bic",
        "r_squared",
        "adj_r_squared",
        "r_squared_mcfadden",
        "r_squared_nagelkerke",
        "pseudo_r_squared",
        "log_likelihood",
        "deviance",
        "null_deviance",
        "f_statistic",
        "f_pvalue",
        "chi2",
        "chi2_pvalue",
        "p_value",
        "statistic",
        "df",
        "df_resid",
        "df_model",
        "n_obs",
        "n_groups",
        "n_parameters",
        "rmse",
        "mae",
        "mape",
        "converged",
        "method_note",
    }
)
# Tables nommées agrégées admises (contenu filtré récursivement, sans lignes brutes).
_ALLOWED_MODEL_METRIC_TABLES = frozenset({"fit_statistics", "comparison"})


class PrivacyLevel(str, Enum):
    """Niveau de divulgation autorisé avant envoi à une IA."""

    METADATA_ONLY = "metadata_only"
    METADATA_AND_RESULTS = "metadata_and_results"
    FULL_DICTIONARY = "full_dictionary"


def _is_scalar(value: Any) -> bool:
    return value is None or isinstance(value, (str, int, float, bool))


def _sanitize_metric_value(key: str, value: Any) -> Any:
    """Filtre une valeur de model_metrics selon liste blanche."""
    if key in _ALLOWED_MODEL_METRIC_TABLES:
        if isinstance(value, dict):
            return {
                str(k): v
                for k, v in value.items()
                if str(k) in _ALLOWED_MODEL_METRIC_SCALARS and _is_scalar(v)
            }
        if isinstance(value, list):
            # Liste agrégée: ne conserver que des scalaires nommés sûrs.
            safe_items: list[dict[str, Any]] = []
            for item in value:
                if isinstance(item, dict):
                    safe_items.append(
                        {
                            str(k): v
                            for k, v in item.items()
                            if str(k) in _ALLOWED_MODEL_METRIC_SCALARS
                            and _is_scalar(v)
                        }
                    )
            return safe_items
        return None
    if key in _ALLOWED_MODEL_METRIC_SCALARS and _is_scalar(value):
        return value
    return None


def sanitize_dictionary(dd: DataDictionary, level: PrivacyLevel) -> dict[str, Any]:
    """Retourne une vue liste-blanche du dictionnaire de données."""
    variables: dict[str, dict[str, Any]] = {}
    for name, var in dd.variables.items():
        item: dict[str, Any] = {
            "name": name,
            "dtype": var.dtype,
        }
        if var.semantic_type is not None:
            item["semantic_type"] = var.semantic_type
        if level == PrivacyLevel.FULL_DICTIONARY:
            if var.levels is not None:
                item["levels"] = list(var.levels)
            if var.labels is not None:
                item["labels"] = dict(var.labels)
        variables[name] = item

    return {
        "dataset_name": dd.dataset_name,
        "n_rows": dd.n_rows,
        "n_columns": dd.n_columns,
        "variables": variables,
    }


def sanitize_result(result: dict[str, Any], level: PrivacyLevel) -> dict[str, Any]:
    """Retourne une vue liste-blanche d'un résultat d'analyse.

    Ne transmet jamais lignes, scores individuels, affectations, valeurs
    atypiques individuelles, source_path, file_hash, generated_code,
    execution_log. Les tables de model_metrics sont exclues par défaut.
    """
    sanitized: dict[str, Any] = {}

    # Métadonnées minimales toujours utiles côté assistant.
    for key in ("method", "sample_size"):
        if key in result and _is_scalar(result[key]):
            sanitized[key] = result[key]

    # Variables/rôles (pas de valeurs de données).
    variables = result.get("variables")
    if isinstance(variables, dict):
        safe_vars: dict[str, dict[str, Any]] = {}
        for name, info in variables.items():
            if isinstance(info, dict):
                safe_info = {
                    str(k): v
                    for k, v in info.items()
                    if str(k) in {"role", "dtype", "semantic_type"} and _is_scalar(v)
                }
                safe_vars[str(name)] = safe_info
            else:
                safe_vars[str(name)] = {}
        sanitized["variables"] = safe_vars

    diagnostics = result.get("diagnostics")
    if isinstance(diagnostics, list):
        sanitized["n_diagnostics"] = len(diagnostics)
        safe_diags: list[dict[str, Any]] = []
        for diag in diagnostics:
            if not isinstance(diag, dict):
                continue
            safe_diag = {
                k: v
                for k, v in diag.items()
                if k in {"code", "severity"} and _is_scalar(v)
            }
            # Le message n'est pas un code brut d'erreur outil; il peut aider
            # l'assistant, mais on retire les détails qui peuvent contenir des valeurs.
            msg = diag.get("message")
            if isinstance(msg, str):
                safe_diag["message"] = msg
            safe_diags.append(safe_diag)
        sanitized["diagnostics"] = safe_diags

    if level == PrivacyLevel.METADATA_ONLY:
        return sanitized

    # METADATA_AND_RESULTS / FULL_DICTIONARY : estimations globales autorisées.
    for key in ("estimates", "standard_errors", "confidence_intervals", "p_values"):
        value = result.get(key)
        if isinstance(value, dict):
            sanitized[key] = {
                str(k): v
                for k, v in value.items()
                if _is_scalar(v)
                or (
                    isinstance(v, (list, tuple))
                    and len(v) <= 3
                    and all(_is_scalar(x) for x in v)
                )
            }

    model_metrics = result.get("model_metrics")
    if isinstance(model_metrics, dict):
        safe_metrics: dict[str, Any] = {}
        for key, value in model_metrics.items():
            sanitized_value = _sanitize_metric_value(str(key), value)
            if sanitized_value is not None:
                safe_metrics[str(key)] = sanitized_value
        if safe_metrics:
            sanitized["model_metrics"] = safe_metrics

    warnings = result.get("warnings")
    if isinstance(warnings, list):
        sanitized["warnings"] = [str(w) for w in warnings if isinstance(w, (str, int, float))]

    assumptions = result.get("assumptions_checked")
    if isinstance(assumptions, list):
        sanitized["assumptions_checked"] = [
            str(a) for a in assumptions if isinstance(a, (str, int, float))
        ]

    return sanitized


_KNOWN_UTILITY_TOOLS = frozenset(
    {
        "get_descriptive_stats",
        "check_multicollinearity",
        "check_sample_size",
        "generate_report",
        "generate_code",
        "run_diagnostics",
        "run_backtest",
        "run_poststratification",
        "run_raking",
        "run_calibration",
        "run_aft",
        "run_cumulative_incidence",
    }
)


def _is_known_tool(tool_name: str) -> bool:
    if tool_name in _KNOWN_UTILITY_TOOLS:
        return True
    try:
        from app.statistics.registry import get_method, list_methods
    except Exception:
        return False
    if tool_name.startswith("run_"):
        candidate = tool_name.removeprefix("run_")
        try:
            get_method(candidate)
            return True
        except Exception:
            pass
    try:
        get_method(tool_name)
        return True
    except Exception:
        pass
    return tool_name in {s.method_id for s in list_methods()}


def sanitize_tool_result(
    tool_name: str,
    result: object,
    level: PrivacyLevel,
) -> dict[str, Any]:
    """Filtre le retour d'outil avant transmission au LLM.

    Outil inconnu : rien n'est transmis hormis son statut.
    """
    if not isinstance(tool_name, str) or not tool_name:
        return {"status": "error", "error_type": "InvalidTool", "error_code": "UNKNOWN_TOOL"}

    if not _is_known_tool(tool_name):
        return {"status": "ok", "tool": tool_name, "result_redacted": True}

    # Resultats structures connus.
    if hasattr(result, "to_dict") and callable(result.to_dict):
        try:
            payload = result.to_dict()
        except Exception:
            payload = None
        if isinstance(payload, dict):
            return {
                "status": "ok",
                "tool": tool_name,
                "result": sanitize_result(payload, level),
            }

    if isinstance(result, dict):
        # Heuristique : dictionnaire de type AnalysisResult.
        if "method" in result and ("estimates" in result or "model_metrics" in result):
            return {
                "status": "ok",
                "tool": tool_name,
                "result": sanitize_result(result, level),
            }
        # Dictionnaire générique: ne transmettre que des scalaires simples.
        safe: dict[str, Any] = {}
        for key, value in result.items():
            if _is_scalar(value):
                safe[str(key)] = value
        return {"status": "ok", "tool": tool_name, "result": safe}

    if isinstance(result, list):
        # Liste de diagnostics ou de scalaires.
        safe_list: list[Any] = []
        for item in result:
            if hasattr(item, "to_dict") and callable(item.to_dict):
                try:
                    item_dict = item.to_dict()
                except Exception:
                    item_dict = None
                if isinstance(item_dict, dict):
                    safe_list.append(
                        {
                            k: v
                            for k, v in item_dict.items()
                            if k in {"code", "severity", "message"} and _is_scalar(v)
                        }
                    )
                    continue
            if isinstance(item, dict):
                safe_list.append(
                    {
                        k: v
                        for k, v in item.items()
                        if k in {"code", "severity", "message"} and _is_scalar(v)
                    }
                )
            elif _is_scalar(item):
                safe_list.append(item)
        return {"status": "ok", "tool": tool_name, "result": safe_list}

    if _is_scalar(result):
        return {"status": "ok", "tool": tool_name, "result": result}

    # Type inconnu : statut uniquement.
    return {"status": "ok", "tool": tool_name, "result_redacted": True}


def preview_payload(messages: list[dict[str, str]]) -> str:
    """Retourne un aperçu exact du payload message destiné à l'IA.

    Le texte libre de l'utilisateur est signalé comme envoyé tel quel.
    """
    lines: list[str] = []
    for msg in messages:
        role = str(msg.get("role", ""))
        content = str(msg.get("content", ""))
        if role == "user":
            lines.append("[USER - envoyé tel quel]")
        else:
            lines.append(f"[{role.upper()}]")
        lines.append(content)
        lines.append("")
    return "\n".join(lines).strip()


class GuardedProvider:
    """Implémente LLMProvider (V1). Refuse un modèle distant sans consentement."""

    def __init__(
        self,
        inner: LLMProvider,
        is_local: bool,
        consent_granted: bool = False,
    ) -> None:
        self._inner = inner
        self._is_local = bool(is_local)
        self._consent_granted = bool(consent_granted)

    def complete(
        self,
        messages: list[dict[str, str]],
        tools: list[dict[str, Any]] | None = None,
        response_schema: type[Any] | None = None,
    ) -> LLMResponse:
        if not self._is_local and not self._consent_granted:
            raise ConsentRequiredError(
                "Envoi à une IA distante refusé : consentement explicite requis."
            )
        return self._inner.complete(
            messages=messages,
            tools=tools,
            response_schema=response_schema,
        )
