"""Génération de plans d'analyse structurés (planner V2, T27.1).

Stratégie en deux étapes :
1) choisir method_id dans un catalogue compact filtré ;
2) fournir uniquement le schéma détaillé de la méthode choisie pour produire
   le plan structuré final.
"""

from __future__ import annotations

import json
from typing import Any

from app.agent.catalog import get_method_catalog
from app.agent.llm_provider import LLMProvider, _extract_json
from app.data.models import DataDictionary
from app.errors import InvalidMethodInputError
from app.planner.models import AnalysisPlan
from app.planner.tool_catalog import get_tool_spec
from app.statistics.registry import get_method, list_methods

_PLANNER_SYSTEM_PROMPT = """Tu es un expert en méthodologie de recherche et en statistiques.

Ton rôle : proposer un plan d'analyse structuré à partir d'une question de recherche et d'un dictionnaire de données.

RÈGLES STRICTES :
1. Tu dois choisir une méthode parmi les méthodes proposées dans le catalogue/schéma fourni. N'invente pas de méthode.
2. Si la question est ambiguë ou si les variables mentionnées n'existent pas dans le dictionnaire de données, retourne confidence='low' plutôt qu'un plan hasardeux.
3. Le nom des variables (outcome_variable, predictor_variables) doit correspondre EXACTEMENT aux noms dans le dictionnaire de données.
4. assumptions_to_check doit lister les hypothèses statistiques pertinentes pour la méthode choisie.
5. Tu dois répondre UNIQUEMENT avec un objet JSON valide, sans aucun texte additionnel, sans markdown.
"""


def _variables_summary(data_dictionary: DataDictionary) -> str:
    lines = []
    for var_name, var in data_dictionary.variables.items():
        role_hint = ""
        if var.semantic_type:
            role_hint = f" ({var.semantic_type}"
            if var.levels:
                role_hint += f", modalités: {var.levels[:5]}"
            role_hint += ")"
        lines.append(f"- {var_name}{role_hint}")
    return "\n".join(lines)


def validate_plan(plan: AnalysisPlan, data_dictionary: DataDictionary | None = None) -> AnalysisPlan:
    """Vérifie que la méthode proposée existe dans le registre et que les variables existent."""
    try:
        get_method(plan.proposed_method)
    except KeyError as exc:
        # tolerate common run_ prefix
        normalized = plan.proposed_method.removeprefix("run_")
        try:
            get_method(normalized)
        except KeyError:
            known = [s.method_id for s in list_methods()]
            raise InvalidMethodInputError(
                f"Méthode proposée inconnue du registre : '{plan.proposed_method}'. "
                f"Méthodes connues (extrait) : {known[:20]}"
            ) from exc
        plan.proposed_method = normalized

    if data_dictionary is not None:
        known_vars = set(data_dictionary.variables.keys())
        missing = [v for v in [plan.outcome_variable, *plan.predictor_variables] if v not in known_vars]
        if missing:
            raise InvalidMethodInputError(
                f"Variable(s) inconnue(s) dans le dictionnaire de données : {missing}"
            )
    return plan


def _choose_method_or_plan(
    question: str,
    data_dictionary: DataDictionary,
    llm: LLMProvider,
    catalog: list[dict[str, Any]],
) -> tuple[str | None, AnalysisPlan | None]:
    """Étape 1: choisir method_id dans le catalogue compact.

    Compatibilité: si le LLM retourne directement un AnalysisPlan complet,
    on l'accepte.
    """
    context = f"""Question de recherche : {question}

Dictionnaire de données (dataset '{data_dictionary.dataset_name}', {data_dictionary.n_rows} lignes, {data_dictionary.n_columns} colonnes) :
{_variables_summary(data_dictionary)}

Catalogue compact des méthodes disponibles (choisis UNE méthode) :
{json.dumps(catalog, ensure_ascii=False, indent=2)}

Réponds UNIQUEMENT en JSON avec ce format :
{{"method_id": "...", "confidence": "high|medium|low", "reason": "..."}}
"""
    response = llm.complete(
        messages=[
            {"role": "system", "content": "Tu choisis une méthode statistique dans un catalogue. Réponds uniquement en JSON."},
            {"role": "user", "content": context},
        ],
    )
    if response.structured_output and isinstance(response.structured_output, AnalysisPlan):
        return None, response.structured_output
    if not response.text:
        raise ValueError("Le LLM n'a retourné ni texte ni output structuré.")
    try:
        data = json.loads(_extract_json(response.text))
    except Exception as e:
        # compat: old behavior surfaced parsing error as invalid plan
        raise ValueError(
            f"Le LLM n'a pas retourné un plan d'analyse valide. Erreur : {e}. "
            f"Texte brut reçu (début) : {response.text[:300]}"
        ) from e
    # compat: full plan returned directly (only if it looks complete)
    plan_keys = {"proposed_method", "outcome_variable", "predictor_variables", "study_design"}
    if plan_keys.issubset(data.keys()):
        try:
            return None, AnalysisPlan.model_validate(data)
        except Exception:
            # fall through to method_id extraction
            pass
    method_id = data.get("method_id") or data.get("method") or data.get("proposed_method")
    if not isinstance(method_id, str) or not method_id:
        # last resort: if it looks like a partial plan, try to validate (better error)
        if "proposed_method" in data and "outcome_variable" in data:
            return None, AnalysisPlan.model_validate(data)
        raise ValueError(f"Choix de méthode invalide : {data!r}")
    return method_id, None


def build_analysis_plan(
    question: str,
    data_dictionary: DataDictionary,
    llm: LLMProvider,
) -> AnalysisPlan:
    """Génère un plan d'analyse structuré (2 étapes)."""
    catalog = get_method_catalog(data_dictionary=data_dictionary)

    # Étape 1 : sélection méthode (catalogue compact uniquement)
    try:
        selected_method, direct_plan = _choose_method_or_plan(question, data_dictionary, llm, catalog)
    except Exception as first_err:
        # Fallback robuste: ancien comportement en une étape (catalogue compact en contexte)
        selected_method, direct_plan = None, None
        context = f"""Question de recherche : {question}

Dictionnaire de données (dataset '{data_dictionary.dataset_name}', {data_dictionary.n_rows} lignes, {data_dictionary.n_columns} colonnes) :
{_variables_summary(data_dictionary)}

Catalogue des méthodes disponibles (method_id à utiliser dans proposed_method) :
{json.dumps(catalog, ensure_ascii=False, indent=2)}

Propose un plan d'analyse structuré en respectant le schéma JSON attendu."""
        response = llm.complete(
            messages=[{"role": "system", "content": _PLANNER_SYSTEM_PROMPT}, {"role": "user", "content": context}],
            response_schema=AnalysisPlan,
        )
        if response.structured_output and isinstance(response.structured_output, AnalysisPlan):
            return validate_plan(response.structured_output, data_dictionary)
        if response.text:
            try:
                raw = json.loads(_extract_json(response.text))
                if isinstance(raw, dict):
                    if "proposed_method" not in raw and "method_id" in raw:
                        raw["proposed_method"] = raw.get("method_id")
                    raw.setdefault("research_question", question)
                    raw.setdefault("confidence", "medium")
                    raw.setdefault("assumptions_to_check", [])
                    raw.setdefault("predictor_variables", [])
                    raw.setdefault("rationale", "Plan généré automatiquement (fallback).")
                    if not raw.get("study_design"):
                        pm = str(raw.get("proposed_method") or "")
                        if any(k in pm for k in ["t_test", "anova", "mann_whitney", "kruskal", "wilcoxon"]):
                            raw["study_design"] = "comparative"
                        elif any(k in pm for k in ["regression", "forest", "boost", "ml_", "arima", "forecast"]):
                            raw["study_design"] = "predictive"
                        else:
                            raw["study_design"] = "associative"
                plan = AnalysisPlan.model_validate(raw)
                return validate_plan(plan, data_dictionary)
            except Exception as e:
                raise ValueError(
                    f"Le LLM n'a pas retourné un plan d'analyse valide. Erreur : {e}. "
                    f"Texte brut reçu (début) : {response.text[:300]}"
                ) from e
        raise ValueError("Le LLM n'a retourné ni texte ni output structuré.") from first_err

    if direct_plan is not None:
        return validate_plan(direct_plan, data_dictionary)

    # Étape 2 : schéma détaillé de la méthode choisie uniquement
    detailed_schema = get_tool_spec(selected_method or "")
    selected_entry = next(
        (m for m in catalog if m["method_id"] == selected_method or f"run_{m['method_id']}" == selected_method),
        None,
    )
    method_context = {
        "selected_method_id": selected_method,
        "catalog_entry": selected_entry,
        "detailed_schema": detailed_schema,
    }

    context = f"""Question de recherche : {question}

Dictionnaire de données (dataset '{data_dictionary.dataset_name}', {data_dictionary.n_rows} lignes, {data_dictionary.n_columns} colonnes) :
{_variables_summary(data_dictionary)}

Méthode choisie (utilise uniquement cette méthode) :
{json.dumps(method_context, ensure_ascii=False, indent=2)}

Retourne UNIQUEMENT un JSON avec EXACTEMENT ces clés :
- research_question (string)
- outcome_variable (string, nom exact du dictionnaire)
- predictor_variables (liste de strings, noms exacts du dictionnaire)
- study_design ("cross_sectional"|"comparative"|"associative"|"predictive")
- proposed_method (string, utiliser "{selected_method}")
- reference_category (string ou null)
- assumptions_to_check (liste de strings)
- rationale (string court)
- confidence ("low"|"medium"|"high")"""

    messages = [
        {"role": "system", "content": _PLANNER_SYSTEM_PROMPT},
        {"role": "user", "content": context},
    ]

    response = llm.complete(
        messages=messages,
        response_schema=AnalysisPlan,
    )

    def _normalize_plan_payload(payload: dict[str, Any]) -> dict[str, Any]:
        data = dict(payload)
        if "proposed_method" not in data and "method_id" in data:
            data["proposed_method"] = data.get("method_id")
        if "proposed_method" not in data and selected_method:
            data["proposed_method"] = selected_method
        if "research_question" not in data or not data.get("research_question"):
            data["research_question"] = question
        if "confidence" not in data or not data.get("confidence"):
            data["confidence"] = "medium"
        if "rationale" not in data or not data.get("rationale"):
            data["rationale"] = f"Méthode sélectionnée par catalogue : {data.get('proposed_method', selected_method)}."
        if "assumptions_to_check" not in data or data.get("assumptions_to_check") is None:
            data["assumptions_to_check"] = []
        if "predictor_variables" not in data or data.get("predictor_variables") is None:
            data["predictor_variables"] = []
        if "study_design" not in data or not data.get("study_design"):
            pm = str(data.get("proposed_method") or selected_method or "")
            if any(k in pm for k in ["t_test", "anova", "mann_whitney", "kruskal", "wilcoxon"]):
                data["study_design"] = "comparative"
            elif any(k in pm for k in ["regression", "forest", "boost", "ml_", "arima", "forecast"]):
                data["study_design"] = "predictive"
            else:
                data["study_design"] = "associative"
        return data

    if response.structured_output and isinstance(response.structured_output, AnalysisPlan):
        return validate_plan(response.structured_output, data_dictionary)

    if response.text:
        try:
            clean_text = _extract_json(response.text)
            raw = json.loads(clean_text)
            if isinstance(raw, dict):
                raw = _normalize_plan_payload(raw)
            plan = AnalysisPlan.model_validate(raw)
            return validate_plan(plan, data_dictionary)
        except Exception as e:
            raise ValueError(
                f"Le LLM n'a pas retourné un plan d'analyse valide. Erreur : {e}. "
                f"Texte brut reçu (début) : {response.text[:300]}"
            ) from e

    raise ValueError("Le LLM n'a retourné ni texte ni output structuré.")


def needs_clarification(plan: AnalysisPlan) -> bool:
    """Détermine si le plan nécessite une clarification utilisateur."""
    return plan.confidence == "low"
