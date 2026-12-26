"""Génération de plans d'analyse structurés (planner V2, T27.1).

Stratégie en deux étapes :
1) choisir method_id dans un catalogue compact filtré ;
2) fournir uniquement le schéma détaillé de la méthode choisie pour produire
   le plan structuré final.
"""

from __future__ import annotations

import json
from typing import Any, Literal

from app.agent.catalog import get_method_catalog
from app.agent.llm_provider import LLMProvider, _extract_json
from app.agent.privacy import PrivacyLevel, sanitize_dictionary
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
3. Le nom des variables (outcome_variable, predictor_variables) doit correspondre EXACTEMENT aux noms dans le dictionnaire de données. N'invente jamais de nom de variable ; si la question utilise un synonyme, mappe-le au nom exact du dictionnaire.
4. assumptions_to_check doit lister les hypothèses statistiques pertinentes pour la méthode choisie.
5. Applique la grille de décision fournie : choisis le test/méthode le plus spécifique et adapté (ne choisis pas une régression générique quand un test de comparaison/association/normalité/corrélation non paramétrique est explicitement indiqué par la question).
6. Tu dois répondre UNIQUEMENT avec un objet JSON valide, sans aucun texte additionnel, sans markdown.
"""


def _variables_summary(
    data_dictionary: DataDictionary,
    privacy_level: PrivacyLevel = PrivacyLevel.METADATA_ONLY,
) -> str:
    sanitized = sanitize_dictionary(data_dictionary, privacy_level)
    lines = []
    for var_name, var in sanitized.get("variables", {}).items():
        role_hint = ""
        semantic_type = var.get("semantic_type")
        levels = var.get("levels")
        if semantic_type:
            role_hint = f" ({semantic_type}"
            if levels:
                role_hint += f", modalités: {levels[:5]}"
            role_hint += ")"
        lines.append(f"- {var_name}{role_hint}")
    return "\n".join(lines)


def _variables_summary_from_payload(sanitized: dict[str, Any]) -> str:
    lines = []
    for var_name, var in sanitized.get("variables", {}).items():
        role_hint = ""
        semantic_type = var.get("semantic_type")
        levels = var.get("levels")
        if semantic_type:
            role_hint = f" ({semantic_type}"
            if levels:
                role_hint += f", modalités: {levels[:5]}"
            role_hint += ")"
        lines.append(f"- {var_name}{role_hint}")
    return "\n".join(lines)


def normalize_method_id(method_id: str) -> str:
    """Normalise un identifiant de méthode (préfixe run_, alias registre)."""
    candidate = (method_id or "").strip()
    if not candidate:
        return candidate
    aliases = {
        "aft": "aft_regression",
    }
    candidate = aliases.get(candidate, candidate)
    no_prefix = candidate.removeprefix("run_")
    no_prefix = aliases.get(no_prefix, no_prefix)
    try:
        get_method(candidate)
        return candidate
    except KeyError:
        pass
    try:
        get_method(no_prefix)
        return no_prefix
    except KeyError:
        pass
    with_prefix = f"run_{no_prefix}"
    try:
        get_method(with_prefix)
        return with_prefix
    except KeyError:
        return candidate


def _method_compatibility_issues(
    plan: AnalysisPlan,
    data_dictionary: DataDictionary | None,
) -> list[str]:
    """Contrôles de compatibilité basés sur métadonnées disponibles (registre + dictionnaire)."""
    issues: list[str] = []
    try:
        spec, _ = get_method(normalize_method_id(plan.proposed_method))
    except KeyError:
        return issues
    if data_dictionary is None:
        return issues

    vars_meta = data_dictionary.variables

    def kind(name: str) -> str:
        v = vars_meta.get(name)
        if v is None:
            return "unknown"
        sem = getattr(v, "semantic_type", None)
        dt = getattr(v, "dtype", None)
        if sem == "binary":
            return "binary"
        if sem == "count":
            return "count"
        if sem == "ordinal" or dt in {"categorical", "text"}:
            return "categorical"
        if sem == "continuous" or dt == "numeric":
            return "numeric"
        return "unknown"

    def matches(expected: list[str], actual: str) -> bool:
        if not expected or "any" in expected:
            return True
        if actual == "unknown":
            return True  # métadonnée insuffisante: ne pas bloquer à tort
        mapping = {
            "numeric": {"numeric", "continuous", "quantitative", "count"},
            "continuous": {"numeric", "continuous", "quantitative"},
            "quantitative": {"numeric", "continuous", "quantitative", "count"},
            "count": {"count", "numeric", "continuous", "quantitative"},
            "binary": {"binary", "binaire", "categorical"},
            "binaire": {"binary", "binaire", "categorical"},
            "categorical": {"categorical", "binary", "binaire", "ordinal", "catégorielle", "categorielle"},
            "catégorielle": {"categorical", "binary", "binaire", "ordinal", "catégorielle", "categorielle"},
            "categorielle": {"categorical", "binary", "binaire", "ordinal", "catégorielle", "categorielle"},
            "ordinal": {"categorical", "ordinal", "catégorielle", "categorielle"},
            "duration": {"numeric", "continuous", "quantitative", "duration"},
        }
        allowed: set[str] = set()
        for e in expected:
            key = str(e).lower()
            allowed |= mapping.get(key, {key, e})
        # cas spéciaux méthode
        if spec.method_id == "proportion_test" and actual in {"binary", "categorical"}:
            return True
        return actual in allowed

    out_kind = kind(plan.outcome_variable)
    if out_kind != "unknown" and spec.outcome_types and not matches(spec.outcome_types, out_kind):
        issues.append(
            f"Outcome '{plan.outcome_variable}' (type {out_kind}) incompatible avec {spec.method_id} (attendu: {spec.outcome_types})."
        )

    pred_kinds = [kind(p) for p in plan.predictor_variables]
    if spec.predictor_types and pred_kinds:
        # au moins un prédicteur doit être compatible quand la méthode attend des prédicteurs
        known_preds = [pk for pk in pred_kinds if pk != "unknown"]
        if known_preds and not any(matches(spec.predictor_types, pk) for pk in known_preds):
            issues.append(
                f"Prédicteurs {plan.predictor_variables} incompatibles avec {spec.method_id} (attendu: {spec.predictor_types})."
            )

    # exigences minimales de rôle
    if spec.method_id == "ancova":
        has_group = any(kind(p) in {"binary", "categorical"} for p in plan.predictor_variables)
        has_covariate = any(kind(p) in {"numeric", "count"} for p in plan.predictor_variables)
        if not (has_group and has_covariate):
            issues.append("ANCOVA requiert au moins un facteur de groupe et une covariable d'ajustement.")
    if spec.family == "survival" and out_kind not in {"numeric", "unknown"}:
        # on ne peut pas prouver temps/événement sans colonnes dédiées; signaler l'incertitude
        issues.append("Analyse de survie: la variable outcome doit représenter un temps (numérique).")
    return issues


def validate_plan(
    plan: AnalysisPlan,
    data_dictionary: DataDictionary | None = None,
    *,
    allowed_method_ids: set[str] | None = None,
) -> AnalysisPlan:
    """Vérifie que la méthode proposée existe dans le registre et que les variables existent."""
    plan.proposed_method = normalize_method_id(plan.proposed_method)
    try:
        get_method(plan.proposed_method)
    except KeyError as exc:
        known = [s.method_id for s in list_methods()]
        raise InvalidMethodInputError(
            f"Méthode proposée inconnue du registre : '{plan.proposed_method}'. "
            f"Méthodes connues (extrait) : {known[:20]}"
        ) from exc

    if allowed_method_ids is not None:
        allowed = {normalize_method_id(m) for m in allowed_method_ids}
        if normalize_method_id(plan.proposed_method) not in allowed:
            raise InvalidMethodInputError(
                f"Méthode proposée hors catalogue filtré : '{plan.proposed_method}'."
            )

    if data_dictionary is not None:
        known_vars = set(data_dictionary.variables.keys())
        missing = [v for v in [plan.outcome_variable, *plan.predictor_variables] if v not in known_vars]
        if missing:
            raise InvalidMethodInputError(
                f"Variable(s) inconnue(s) dans le dictionnaire de données : {missing}"
            )

    issues = _method_compatibility_issues(plan, data_dictionary)
    if issues:
        # Ne pas inventer un plan: signaler l'incertitude et conserver une raison exploitable.
        plan.confidence = "low"
        reason = " ".join(issues)
        plan.rationale = (plan.rationale + " | Contrôle de compatibilité: " + reason).strip()
        plan.assumptions_to_check = list(dict.fromkeys([*plan.assumptions_to_check, "Vérifier la compatibilité méthode/variables/types"]))
    return plan


def _choose_method_or_plan(
    question: str,
    data_dictionary: DataDictionary,
    llm: LLMProvider,
    catalog: list[dict[str, Any]],
    privacy_level: PrivacyLevel = PrivacyLevel.METADATA_ONLY,
) -> tuple[str | None, AnalysisPlan | None, str, str]:
    """Étape 1: choisir method_id dans le catalogue compact.

    Retourne (method_id, direct_plan, confidence, reason).
    Compatibilité: si le LLM retourne directement un AnalysisPlan complet,
    on l'accepte.
    """
    sanitized = sanitize_dictionary(data_dictionary, privacy_level)
    allowed_vars = list(sanitized.get("variables", {}).keys())
    context = f"""Question de recherche : {question}

Dictionnaire de données (dataset '{sanitized.get("dataset_name", "")}', {sanitized.get("n_rows", 0)} lignes, {sanitized.get("n_columns", 0)} colonnes) :
{_variables_summary_from_payload(sanitized)}

Noms exacts de variables autorisés (utiliser UNIQUEMENT ces noms) :
{json.dumps(allowed_vars, ensure_ascii=False)}

{_decision_guide_text()}

Catalogue compact des méthodes disponibles (déjà filtré/priorisé ; choisis UNE méthode parmi cette liste) :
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
        return None, response.structured_output, response.structured_output.confidence, response.structured_output.rationale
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
            plan = AnalysisPlan.model_validate(data)
            return None, plan, plan.confidence, plan.rationale
        except Exception:
            # fall through to method_id extraction
            pass
    method_id = data.get("method_id") or data.get("method") or data.get("proposed_method")
    confidence = str(data.get("confidence") or "medium")
    if confidence not in {"low", "medium", "high"}:
        confidence = "medium"
    reason = str(data.get("reason") or data.get("rationale") or "").strip()
    if not isinstance(method_id, str) or not method_id:
        # last resort: if it looks like a partial plan, try to validate (better error)
        if "proposed_method" in data and "outcome_variable" in data:
            plan = AnalysisPlan.model_validate(data)
            return None, plan, plan.confidence, plan.rationale
        raise ValueError(f"Choix de méthode invalide : {data!r}")
    return normalize_method_id(method_id), None, confidence, reason


def _norm_text(text: str) -> str:
    import re
    import unicodedata
    t = unicodedata.normalize("NFKD", text.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = re.sub(r"[^a-z0-9_]+", " ", t)
    return " ".join(t.split())


def _contains_phrase(text_norm: str, phrase: str) -> bool:
    import re
    p = _norm_text(phrase)
    if not p:
        return False
    return re.search(rf"(?<!\w){re.escape(p)}(?!\w)", text_norm) is not None


def _question_hints(question: str) -> dict[str, bool]:
    q = _norm_text(question)
    has_pairing = any(_contains_phrase(q, k) for k in ["apparie", "appariee", "apparies", "appariees", "avant apres", "pre post", "meme sujet", "memes sujets", "mesures repetees", "mesure repetee", "matched", "pairwise"])
    has_repeated = has_pairing or any(_contains_phrase(q, k) for k in ["longitudinal", "repetee", "repetees", "suivi", "panel"])
    has_adjust = any(_contains_phrase(q, k) for k in ["ajuste", "ajustee", "ajustement", "en controlant", "controlant", "covariable", "covariables", "en tenant compte"])
    has_probability = any(_contains_phrase(q, k) for k in ["probabilite", "probabilites", "odds", "risque de"])
    has_predict = has_probability or any(_contains_phrase(q, k) for k in ["predire", "prediction", "predire a partir", "modele predictif", "classifier", "pronostiquer"])
    has_causal = any(_contains_phrase(q, k) for k in ["causal", "effet causal", "impact causal"])
    has_assoc = any(_contains_phrase(q, k) for k in ["association", "associe", "associee", "lien", "relation", "correl", "depend"])
    has_compare = any(_contains_phrase(q, k) for k in ["comparer", "comparaison", "difference", "differ", "plus eleve", "plus faible", "versus", "vs"])
    has_describe = any(_contains_phrase(q, k) for k in ["resumer", "decrire", "description", "distribution", "frequence", "tableau de frequence", "effectif"])
    return {
        "compare": has_compare,
        "predict": has_predict,
        "adjust": has_adjust,
        "associate": has_assoc,
        "describe": has_describe,
        "normality": any(_contains_phrase(q, k) for k in ["normal", "normalite", "gauss", "gaussien"]),
        "outliers": any(_contains_phrase(q, k) for k in ["atypique", "atypiques", "outlier", "outliers", "aberrant", "aberrantes", "extreme", "extremes"]),
        "frequency": any(_contains_phrase(q, k) for k in ["frequence", "frequences", "tableau de frequence", "effectif", "effectifs"]),
        "median": any(_contains_phrase(q, k) for k in ["mediane", "medianes"]),
        "nonparametric": any(_contains_phrase(q, k) for k in ["non parametrique", "non parametriques", "rang", "rangs"]),
        "proportion": any(_contains_phrase(q, k) for k in ["proportion", "proportions", "pourcentage", "taux"]),
        "one_sample": any(_contains_phrase(q, k) for k in ["different de", "egal a", "superieur a", "inferieur a"]) and ("moyen" in q or "moyenne" in q or "proportion" in q),
        "survival": any(_contains_phrase(q, k) for k in ["survie", "temps jusqu", "delai avant", "hazard", "risque cumule", "incidence cumulee", "kaplan", "logrank", "cox"]),
        "timeseries": any(_contains_phrase(q, k) for k in ["serie temporelle", "series temporelles", "prevision", "forecast", "saisonnalite", "tendance", "stationnarite", "stationnaire", "arima", "granger", "cointegration"]),
        "mixed": any(_contains_phrase(q, k) for k in ["effet aleatoire", "effets aleatoires", "multiniveau", "hierarchique", "regroupement", "cluster", "groupe aleatoire"]),
        "repeated": has_repeated,
        "paired": has_pairing,
        "causal": has_causal,
        "probability": has_probability,
    }


def _mentioned_variables(question: str, data_dictionary: DataDictionary) -> list[str]:
    """Trouve les variables mentionnées explicitement (frontières de token), sans inférer les rôles."""
    q = _norm_text(question)
    found: list[tuple[int, str]] = []
    import re
    for name in data_dictionary.variables:
        n = _norm_text(name)
        n_space = n.replace("_", " ")
        pattern = rf"(?<!\w){re.escape(n)}(?!\w)"
        m = re.search(pattern, q)
        if not m and n_space != n:
            m = re.search(rf"(?<!\w){re.escape(n_space)}(?!\w)", q)
        if m:
            found.append((m.start(), name))
    found.sort(key=lambda x: x[0])
    # dédoublonnage en conservant l'ordre
    seen: set[str] = set()
    out: list[str] = []
    for _, name in found:
        if name not in seen:
            seen.add(name)
            out.append(name)
    return out


def _infer_roles(question: str, data_dictionary: DataDictionary) -> dict[str, Any]:
    """Heuristique prudente des rôles (aide au classement uniquement, jamais vérité absolue)."""
    q = _norm_text(question)
    mentioned = _mentioned_variables(question, data_dictionary)
    outcome: str | None = None
    predictors: list[str] = []
    ambiguous = False
    reason = ""

    # motifs explicites FR (ordre sémantique) - prudents, jamais seule source de vérité
    import re

    # "effet/influence ... de X sur Y" => X prédicteur, Y outcome
    m_effet = re.search(r"\b(effet|influence|impact)\b.*?\bde\b\s+(.+?)\s+\bsur\b\s+(.+)", q)
    if m_effet:
        x_txt = _norm_text(m_effet.group(2))
        y_txt = _norm_text(m_effet.group(3))
        for name in mentioned:
            n = _norm_text(name)
            if outcome is None and (re.search(rf"(?<!\w){re.escape(n)}(?!\w)", y_txt)):
                outcome = name
            if re.search(rf"(?<!\w){re.escape(n)}(?!\w)", x_txt):
                predictors.append(name)
    # "predire Y a partir de X"
    m_pred = re.search(r"\b(predire|prediction de)\b\s+(.+?)\s+\b(a partir de|selon|par|en fonction de|avec)\b\s+(.+)", q)
    if m_pred and outcome is None:
        y_txt = _norm_text(m_pred.group(2))
        x_txt = _norm_text(m_pred.group(4))
        for name in mentioned:
            n = _norm_text(name)
            if outcome is None and re.search(rf"(?<!\w){re.escape(n)}(?!\w)", y_txt):
                outcome = name
            if re.search(rf"(?<!\w){re.escape(n)}(?!\w)", x_txt) and name != outcome:
                predictors.append(name)
    # "Y differe-t-il selon X" / "comparer Y entre X"
    m_comp = re.search(r"(.+?)\s+\b(differe|different|varie|compare)\b.*?\b(selon|entre|par)\b\s+(.+)", q)
    if m_comp and outcome is None:
        y_txt = _norm_text(m_comp.group(1))
        x_txt = _norm_text(m_comp.group(4))
        for name in mentioned:
            n = _norm_text(name)
            if outcome is None and re.search(rf"(?<!\w){re.escape(n)}(?!\w)", y_txt):
                outcome = name
            if re.search(rf"(?<!\w){re.escape(n)}(?!\w)", x_txt) and name != outcome:
                predictors.append(name)

    # fallback prudent: ne pas imposer le premier mentionné comme outcome
    if outcome is None and len(mentioned) == 1:
        # une seule variable mentionnée: souvent c'est la variable analysée (outcome)
        outcome = mentioned[0]
    elif outcome is None and len(mentioned) > 1:
        ambiguous = True
        reason = "Rôles des variables ambigus dans la question (impossible de déterminer outcome/prédicteurs avec certitude)."

    predictors = [p for p in dict.fromkeys(predictors) if p != outcome]
    return {
        "mentioned": mentioned,
        "outcome_guess": outcome,
        "predictor_guesses": predictors,
        "ambiguous_roles": ambiguous,
        "role_reason": reason,
    }


def _prioritize_catalog(question: str, data_dictionary: DataDictionary, catalog: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Priorise les méthodes du catalogue par règles déterministes (guide T27.3).

    Ne retire aucune méthode (le LLM garde le choix), mais place les plus pertinentes en tête.
    Les heuristiques linguistiques aident le classement ; elles ne remplacent pas le LLM.
    """
    if not catalog:
        return catalog
    hints = _question_hints(question)
    q = _norm_text(question)
    vars_meta = data_dictionary.variables
    roles = _infer_roles(question, data_dictionary)

    def var_kind(name: str | None) -> str:
        if not name or name not in vars_meta:
            return "unknown"
        v = vars_meta[name]
        sem = getattr(v, "semantic_type", None)
        dt = getattr(v, "dtype", None)
        if sem == "binary":
            return "binary"
        if sem == "count":
            return "count"
        if sem in {"ordinal"} or dt in {"categorical", "text"}:
            return "categorical"
        if sem in {"continuous"} or dt == "numeric":
            return "numeric"
        return "unknown"

    outcome_guess = roles.get("outcome_guess")
    predictor_guesses = roles.get("predictor_guesses") or []
    predictor_guess = predictor_guesses[0] if predictor_guesses else None
    outcome_kind = var_kind(outcome_guess)
    predictor_kind = var_kind(predictor_guess)
    n_groups = None
    if predictor_guess and predictor_guess in vars_meta:
        levels = getattr(vars_meta[predictor_guess], "levels", None)
        if isinstance(levels, list) and len(levels) >= 2:
            n_groups = len(levels)

    def score(entry: dict[str, Any]) -> int:
        mid = normalize_method_id(str(entry.get("method_id") or ""))
        family = str(entry.get("family") or "")
        s = 0

        # intention générale
        if hints["normality"] and mid == "run_normality_tests":
            s += 120
        if hints["outliers"] and mid == "detect_outliers":
            s += 120
        if hints["frequency"] and mid == "frequency_table":
            s += 100
        if hints["describe"] and not hints["compare"] and not hints["predict"] and not hints["adjust"] and mid == "summarize_variables":
            s += 70
        if hints["survival"] and family == "survival":
            s += 40
        if hints["timeseries"] and family == "timeseries":
            s += 40
        if hints["mixed"] and family in {"mixed", "longitudinal"}:
            s += 50
        if hints["repeated"] and mid in {"repeated_measures_anova", "friedman", "paired_t_test", "wilcoxon_signed_rank", "gee_regression"}:
            s += 60

        # association/corrélation
        if hints["associate"] and not hints["predict"] and not hints["adjust"]:
            if mid == "run_correlation" and outcome_kind in {"numeric", "unknown"} and predictor_kind in {"numeric", "unknown"} and not hints["median"] and not hints["nonparametric"] and not hints["paired"]:
                s += 60
            if mid == "spearman_test" and (hints["nonparametric"] or hints["median"] or outcome_kind == "ordinal" or predictor_kind == "ordinal" or "monotone" in q):
                s += 70
            if mid == "kendall_test" and (outcome_kind == "ordinal" or predictor_kind == "ordinal" or "kendall" in q or "tau" in q or ("rang" in q and "petit" in q) or "ex aequo" in q):
                s += 70
            if mid == "chi_square" and outcome_kind in {"binary", "categorical", "unknown"} and predictor_kind in {"binary", "categorical", "unknown"} and not hints["paired"]:
                s += 60

        # comparaison
        if hints["compare"] and not hints["adjust"] and not hints["predict"]:
            if predictor_kind in {"binary", "categorical", "unknown"} and outcome_kind in {"numeric", "unknown"}:
                if hints["paired"] or hints["repeated"]:
                    nonparam = hints["median"] or hints["nonparametric"] or outcome_kind == "ordinal"
                    if nonparam and mid == "wilcoxon_signed_rank":
                        s += 90
                    if mid == "paired_t_test":
                        s += 80
                    if mid == "repeated_measures_anova":
                        s += 75
                    if nonparam and mid == "friedman":
                        s += 85
                else:
                    if hints["median"] or hints["nonparametric"] or outcome_kind == "ordinal":
                        if mid == "mann_whitney" and (n_groups == 2 or n_groups is None):
                            s += 85
                        if mid == "kruskal_wallis" and (n_groups is None or n_groups > 2):
                            s += 80
                    else:
                        if mid == "t_test" and (n_groups == 2 or n_groups is None):
                            s += 80
                        if mid == "welch_t_test" and (n_groups == 2 or n_groups is None):
                            s += 70
                        if mid == "anova" and (n_groups is None or n_groups > 2):
                            s += 80
                        if mid == "welch_anova" and (n_groups is None or n_groups > 2):
                            s += 70
            if outcome_kind in {"binary", "categorical", "unknown"} and predictor_kind in {"binary", "categorical", "unknown"}:
                if hints["paired"]:
                    # McNemar absent du registre: ne pas favoriser un test indépendant
                    if mid in {"chi_square", "fisher_exact", "proportion_test"}:
                        s -= 20
                else:
                    if mid == "proportion_test" and (hints["proportion"] or n_groups == 2):
                        s += 75
                    if mid == "chi_square":
                        s += 70
                    if mid == "fisher_exact" and ("petit" in q or "effectif" in q or "exact" in q):
                        s += 75

        # un échantillon / proportion
        if hints["one_sample"] and outcome_kind in {"numeric", "unknown"} and mid == "one_sample_t_test":
            s += 95
        if hints["one_sample"] and outcome_kind in {"binary", "categorical", "unknown"} and mid == "proportion_test":
            s += 85

        # prédiction / ajustement / effet avec covariables
        if hints["predict"] or hints["adjust"] or (hints["causal"] and hints["adjust"]):
            if family == "regression":
                s += 40
            if hints["adjust"] and hints["compare"] and not hints["predict"] and mid == "ancova" and outcome_kind in {"numeric", "unknown"}:
                s += 85
            if outcome_kind == "binary" and mid in {"logistic_regression", "probit_regression", "firth_logistic"}:
                s += 35
            if outcome_kind in {"numeric", "unknown"} and mid == "linear_regression":
                s += 25
            if outcome_kind == "count" and mid in {"poisson_regression", "negative_binomial_regression"}:
                s += 60
            if outcome_kind == "ordinal" and mid == "ordinal_regression":
                s += 60
            if ("ordinal" in q or outcome_kind == "ordinal") and mid == "ordinal_regression":
                s += 20
        if ("comptage" in q or "nombre de" in q) and mid in {"poisson_regression", "negative_binomial_regression"}:
            s += 60

        # survie: seulement si question temps-événement / survie explicite
        if family == "survival":
            if hints["survival"]:
                s += 40
            else:
                s -= 60
        # séries temporelles: seulement si intention série/prévision/stationnarité explicite
        if family == "timeseries":
            if hints["timeseries"]:
                s += 40
            else:
                s -= 60

        # pénalités pour éviter les choix génériques quand un test ciblé est évident
        if hints["compare"] and not hints["adjust"] and not hints["predict"] and not hints["causal"] and mid in {"linear_regression", "logistic_regression", "probit_regression"}:
            s -= 35
        if hints["associate"] and not hints["predict"] and not hints["adjust"] and mid in {"linear_regression", "logistic_regression", "probit_regression"}:
            s -= 20
        if hints["describe"] and not hints["predict"] and not hints["compare"] and family == "regression":
            s -= 20

        # léger bonus cohérence type outcome
        outcome_types = set(entry.get("outcome_types") or [])
        if outcome_kind == "numeric" and ("quantitative" in outcome_types or "numeric" in outcome_types or "continuous" in outcome_types):
            s += 2
        if outcome_kind in {"binary", "categorical"} and ("binary" in outcome_types or "categorical" in outcome_types):
            s += 2
        if outcome_kind == "count" and ("count" in outcome_types or "numeric" in outcome_types):
            s += 2
        return s

    ranked = sorted(catalog, key=lambda e: (-score(e), str(e.get("family") or ""), str(e.get("method_id") or "")))
    return ranked


def _decision_guide_text() -> str:
    return """Grille de décision (à appliquer avant de choisir) :
- Décrire/résumer distribution ou fréquences -> summarize_variables / frequency_table.
- Tester normalité -> run_normality_tests ; détecter valeurs atypiques -> detect_outliers.
- Comparer 2 groupes indépendants (outcome numérique, moyenne) -> t_test (ou welch_t_test si variances inégales) ; >2 groupes -> anova / welch_anova.
- Comparaison non paramétrique/médiane/rangs : 2 groupes indépendants -> mann_whitney ; >2 groupes -> kruskal_wallis.
- Apparié / mêmes sujets / avant-après : 2 mesures -> paired_t_test (param.) ou wilcoxon_signed_rank (non param./rangs) ; >2 mesures répétées -> repeated_measures_anova ou friedman.
- Association entre 2 variables catégorielles -> chi_square (fisher_exact si petits effectifs). Proportion/probabilité comparée entre groupes indépendants (2 groupes, outcome binaire) -> proportion_test en priorité. Proportions appariées (McNemar) : si la méthode n'est pas disponible au catalogue, confidence="low" et demander clarification.
- Corrélation linéaire (2 numériques, relation linéaire) -> run_correlation. Monotone/rangs/variables ordinales -> spearman_test. Kendall (tau) -> kendall_test, pertinent notamment pour variables ordinales, petits échantillons ou nombreux ex æquo.
- Prédire/ajuster/contrôler avec covariables -> régression adaptée au type d'outcome (linear_regression continu ; logistic/probit/firth binaire ; poisson/negative_binomial comptage ; ordinal_regression ordinal).
- ANCOVA seulement si comparaison de groupes AVEC covariable d'ajustement explicite (pas une régression ajustée générique).
- Ne pas choisir une régression uniquement parce que la question contient « influence/effet/facteur/risque » ; vérifier si l'objectif est comparaison, association, prédiction, ajustement ou causal.
- Survie/temps avant événement -> kaplan_meier/logrank_test/cox_ph/aft selon l'objectif. Ne pas choisir survie sur le seul mot « décès » sans variable de temps/délai.
- Séries temporelles/prévision/stationnarité/saisonnalité -> famille timeseries. Ne pas choisir série temporelle sur la seule mention d'une année/mois.
- Données groupées/multiniveau/effet aléatoire -> mixed/glmm ; mesures répétées corrélées -> gee_regression.
- Utiliser les métadonnées du dictionnaire (type, niveaux) ; si l'information manque ou si la compatibilité est incertaine, confidence="low" avec raison précise."""


_CONF_ORDER = {"low": 0, "medium": 1, "high": 2}


def _min_confidence(*values: str) -> Literal["high", "medium", "low"]:
    vals = [v for v in values if v in _CONF_ORDER]
    if not vals:
        return "medium"
    result = min(vals, key=lambda v: _CONF_ORDER[v])
    if result == "low":
        return "low"
    if result == "high":
        return "high"
    return "medium"


def _apply_step1_context(plan: AnalysisPlan, step1_confidence: str, step1_reason: str) -> AnalysisPlan:
    """Empêche l'étape 2 d'augmenter artificiellement la confiance de l'étape 1."""
    plan.confidence = _min_confidence(plan.confidence, step1_confidence)
    if step1_reason and step1_reason not in plan.rationale:
        # conserver une raison exploitable (sans dupliquer)
        plan.rationale = (plan.rationale + f" | Étape 1: {step1_reason}").strip()
    if plan.confidence == "low" and "clarification" not in plan.rationale.lower():
        plan.rationale = (plan.rationale + " | Clarification recommandée avant exécution.").strip()
    return plan


def _post_plan_checks(plan: AnalysisPlan, question: str, catalog: list[dict[str, Any]], data_dictionary: DataDictionary) -> AnalysisPlan:
    """Garde-fous déterministes (métadonnées/hypothèses) sans imposer une interprétation linguistique rigide."""
    hints = _question_hints(question)
    mids = {normalize_method_id(str(m.get('method_id'))) for m in catalog}
    roles = _infer_roles(question, data_dictionary)

    # Proportions appariées: McNemar absent du registre -> ne pas prétendre que chi2/proportion convient.
    if (
        hints["paired"]
        and (hints["proportion"] or hints["compare"])
        and "mcnemar" not in mids
        and plan.proposed_method in {"chi_square", "fisher_exact", "proportion_test"}
    ):
        plan.confidence = "low"
        msg = "Proportions appariées suspectées mais McNemar indisponible au registre; vérifier le design (apparié/indépendant) avant choix."
        if msg not in plan.rationale:
            plan.rationale = (plan.rationale + " | " + msg).strip()

    # Rôles de variables ambigus: conserver une raison exploitable
    if roles.get("ambiguous_roles") and plan.confidence == "high":
        plan.confidence = "medium"
        reason = str(roles.get("role_reason") or "Rôles des variables à confirmer.")
        if reason not in plan.rationale:
            plan.rationale = (plan.rationale + " | " + reason).strip()

    # Survie sans évidence explicite temps-événement -> prudence
    survival_methods = {
        "kaplan_meier", "logrank_test", "cox_ph", "cox_frailty", "aft_regression",
        "aft", "competing_risks", "cumulative_incidence", "weibull_reliability",
    }
    if plan.proposed_method in survival_methods and not hints["survival"]:
        plan.confidence = "low"
        msg = "Méthode de survie proposée sans évidence explicite de temps avant événement/censure; clarification nécessaire."
        if msg not in plan.rationale:
            plan.rationale = (plan.rationale + " | " + msg).strip()

    # Séries temporelles sans intention explicite
    ts_methods = {
        "arima", "stl_decomposition", "holt_winters", "forecast_series", "backtest_series", "backtest",
        "garch", "local_level_model", "unobserved_components", "adf_test", "kpss_test", "cointegration_test",
        "granger_causality", "var", "vecm",
    }
    if normalize_method_id(plan.proposed_method) in ts_methods and not hints["timeseries"]:
        plan.confidence = "low"
        msg = "Méthode de série temporelle proposée sans intention temporelle explicite (prévision/stationnarité/saisonnalité)."
        if msg not in plan.rationale:
            plan.rationale = (plan.rationale + " | " + msg).strip()

    return plan


def build_analysis_plan(
    question: str,
    data_dictionary: DataDictionary,
    llm: LLMProvider,
    privacy_level: PrivacyLevel = PrivacyLevel.METADATA_ONLY,
) -> AnalysisPlan:
    """Génère un plan d'analyse structuré (2 étapes)."""
    catalog = get_method_catalog(data_dictionary=data_dictionary)
    allowed_method_ids = {str(m["method_id"]) for m in catalog}
    if not catalog:
        raise ValueError("Aucune méthode disponible dans le catalogue filtré pour ce dictionnaire de données.")
    catalog = _prioritize_catalog(question, data_dictionary, catalog)
    sanitized = sanitize_dictionary(data_dictionary, privacy_level)

    # Étape 1 : sélection méthode (catalogue compact uniquement)
    step1_confidence = "medium"
    step1_reason = ""
    try:
        selected_method, direct_plan, step1_confidence, step1_reason = _choose_method_or_plan(
            question, data_dictionary, llm, catalog, privacy_level=privacy_level
        )
    except Exception as first_err:
        # Fallback robuste: ancien comportement en une étape (catalogue compact en contexte)
        selected_method, direct_plan = None, None
        allowed_vars = list(sanitized.get("variables", {}).keys())
        context = f"""Question de recherche : {question}

Dictionnaire de données (dataset '{sanitized.get("dataset_name", "")}', {sanitized.get("n_rows", 0)} lignes, {sanitized.get("n_columns", 0)} colonnes) :
{_variables_summary_from_payload(sanitized)}

Noms exacts de variables autorisés (utiliser UNIQUEMENT ces noms) :
{json.dumps(allowed_vars, ensure_ascii=False)}

{_decision_guide_text()}

Catalogue des méthodes disponibles (déjà filtré/priorisé ; method_id à utiliser dans proposed_method) :
{json.dumps(catalog, ensure_ascii=False, indent=2)}

Propose un plan d'analyse structuré en respectant le schéma JSON attendu."""
        response = llm.complete(
            messages=[{"role": "system", "content": _PLANNER_SYSTEM_PROMPT}, {"role": "user", "content": context}],
            response_schema=AnalysisPlan,
        )
        if response.structured_output and isinstance(response.structured_output, AnalysisPlan):
            plan = validate_plan(response.structured_output, data_dictionary, allowed_method_ids=allowed_method_ids)
            return _post_plan_checks(plan, question, catalog, data_dictionary)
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
                plan = validate_plan(plan, data_dictionary, allowed_method_ids=allowed_method_ids)
                return _post_plan_checks(plan, question, catalog, data_dictionary)
            except Exception as e:
                raise ValueError(
                    f"Le LLM n'a pas retourné un plan d'analyse valide. Erreur : {e}. "
                    f"Texte brut reçu (début) : {response.text[:300]}"
                ) from e
        raise ValueError("Le LLM n'a retourné ni texte ni output structuré.") from first_err

    if direct_plan is not None:
        plan = _apply_step1_context(direct_plan, step1_confidence, step1_reason)
        plan = validate_plan(plan, data_dictionary, allowed_method_ids=allowed_method_ids)
        return _post_plan_checks(plan, question, catalog, data_dictionary)

    # Garde-fou: la méthode choisie doit appartenir au catalogue filtré
    if selected_method is not None:
        allowed = set(allowed_method_ids) | {f"run_{m}" for m in allowed_method_ids} | {m.removeprefix("run_") for m in allowed_method_ids}
        if selected_method not in allowed:
            raise InvalidMethodInputError(
                f"Méthode choisie hors catalogue filtré : '{selected_method}'."
            )

    # Étape 2 : schéma détaillé de la méthode choisie uniquement
    selected_method = normalize_method_id(selected_method or "")
    detailed_schema = get_tool_spec(selected_method or "")
    selected_entry = next(
        (m for m in catalog if normalize_method_id(str(m["method_id"])) == selected_method),
        None,
    )
    method_context = {
        "selected_method_id": selected_method,
        "catalog_entry": selected_entry,
        "detailed_schema": detailed_schema,
        "step1_confidence": step1_confidence,
        "step1_reason": step1_reason,
    }

    roles = _infer_roles(question, data_dictionary)
    allowed_vars = list(sanitized.get("variables", {}).keys())
    context = f"""Question de recherche : {question}

Dictionnaire de données (dataset '{sanitized.get("dataset_name", "")}', {sanitized.get("n_rows", 0)} lignes, {sanitized.get("n_columns", 0)} colonnes) :
{_variables_summary_from_payload(sanitized)}

Noms exacts de variables autorisés (utiliser UNIQUEMENT ces noms) :
{json.dumps(allowed_vars, ensure_ascii=False)}

Indices prudents (non contraignants, à vérifier avec la question) :
{json.dumps(roles, ensure_ascii=False)}

Méthode choisie à l'étape 1 (à conserver sauf incohérence manifeste) :
{json.dumps(method_context, ensure_ascii=False, indent=2)}

Retourne UNIQUEMENT un JSON avec EXACTEMENT ces clés :
- research_question (string)
- outcome_variable (string, nom exact du dictionnaire)
- predictor_variables (liste de strings, noms exacts du dictionnaire)
- study_design ("cross_sectional"|"comparative"|"associative"|"predictive"|"longitudinal")
- proposed_method (string, utiliser "{selected_method}")
- reference_category (string ou null)
- assumptions_to_check (liste de strings; inclure les hypothèses à vérifier empiriquement, sans prétendre qu'elles sont déjà vérifiées)
- rationale (string court)
- confidence ("low"|"medium"|"high" ; ne pas augmenter la confiance si l'étape 1 était low)"""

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
        # Garde-fou T27.3: ne jamais dériver vers une méthode hors choix étape 1
        if selected_method:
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
        plan = response.structured_output
        if selected_method:
            plan.proposed_method = selected_method
        plan = _apply_step1_context(plan, step1_confidence, step1_reason)
        plan = validate_plan(plan, data_dictionary, allowed_method_ids=allowed_method_ids)
        return _post_plan_checks(plan, question, catalog, data_dictionary)

    if response.text:
        try:
            clean_text = _extract_json(response.text)
            raw = json.loads(clean_text)
            if isinstance(raw, dict):
                raw = _normalize_plan_payload(raw)
            plan = AnalysisPlan.model_validate(raw)
            plan = _apply_step1_context(plan, step1_confidence, step1_reason)
            plan = validate_plan(plan, data_dictionary, allowed_method_ids=allowed_method_ids)
            return _post_plan_checks(plan, question, catalog, data_dictionary)
        except Exception as e:
            raise ValueError(
                f"Le LLM n'a pas retourné un plan d'analyse valide. Erreur : {e}. "
                f"Texte brut reçu (début) : {response.text[:300]}"
            ) from e

    raise ValueError("Le LLM n'a retourné ni texte ni output structuré.")


def needs_clarification(plan: AnalysisPlan) -> bool:
    """Détermine si le plan nécessite une clarification utilisateur."""
    return plan.confidence == "low"
