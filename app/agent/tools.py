"""Wrappers exposant les fonctions statistiques au tool calling du LLM.

Ce module est le SEUL point d'entrée par lequel l'AI Layer déclenche un calcul
statistique. Il ne reçoit jamais de DataFrame brut depuis le LLM — uniquement
des noms de variables et des arguments structurés.

Contraintes respectées :
    T8  : aucun DataFrame brut envoyé au LLM
    T9  : passage par execute_tool, jamais d'appel direct aux fonctions stats
    T14 : confirmation humaine pour les actions modifiant l'état (gérée par l'orchestrator)
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from app.results.models import AnalysisResult
from app.statistics.registry import get_method, list_methods

# Propriétés communes de description du plan de sondage (Phase 23)
_SURVEY_DESIGN_PROPERTIES: dict[str, Any] = {
    "weight": {
        "type": ["string", "null"],
        "description": "Colonne des poids de sondage (optionnel)",
    },
    "strata": {
        "type": ["string", "null"],
        "description": "Colonne des strates (optionnel)",
    },
    "cluster": {
        "type": ["string", "null"],
        "description": "Colonne de l'unité primaire d'échantillonnage (UPE, optionnel)",
    },
    "fpc": {
        "type": ["string", "null"],
        "description": "Colonne de correction de population finie (optionnel)",
    },
    "nest": {
        "type": "boolean",
        "default": False,
        "description": "Indique si les grappes sont imbriquées dans les strates",
    },
    "domain": {
        "type": ["string", "null"],
        "description": "Colonne définissant les sous-populations (domaines, optionnel)",
    },
}

# ──────────────────────────────────────────────────────────────────────
# Schémas JSON des outils exposés au LLM (tool calling OpenAI-compatible)
# ──────────────────────────────────────────────────────────────────────

# Outils utilitaires non enregistrés comme MethodSpec statistique.
_UTILITY_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_descriptive_stats",
            "description": "Calcule les statistiques descriptives des variables sélectionnées.",
            "parameters": {
                "type": "object",
                "properties": {
                    "variables": {"type": "array", "items": {"type": "string"}, "description": "Variables à décrire"},
                },
                "required": ["variables"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_multicollinearity",
            "description": "Détecte la multicolinéarité entre prédicteurs (VIF).",
            "parameters": {
                "type": "object",
                "properties": {
                    "predictors": {"type": "array", "items": {"type": "string"}, "description": "Variables prédictives"},
                },
                "required": ["predictors"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_sample_size",
            "description": "Vérifie la taille d'échantillon (règle EPV) pour une méthode.",
            "parameters": {
                "type": "object",
                "properties": {
                    "method": {"type": "string", "description": "Méthode statistique"},
                    "n_predictors": {"type": "integer", "description": "Nombre de prédicteurs"},
                },
                "required": ["method", "n_predictors"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_report",
            "description": "Génère un rapport textuel à partir d'un résultat d'analyse.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_code",
            "description": "Génère le code Python reproductible d'un résultat d'analyse.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_diagnostics",
            "description": "Exécute les diagnostics standard sur un résultat d'analyse.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_backtest",
            "description": "Backtest rolling-origin d'un modèle de séries temporelles.",
            "parameters": {
                "type": "object",
                "properties": {
                    "date_col": {"type": "string"},
                    "value_col": {"type": "string"},
                    "method": {"type": "string"},
                    "horizon": {"type": "integer"},
                    "initial_window": {"type": "integer"},
                    "step": {"type": "integer"},
                },
                "required": ["date_col", "value_col", "method"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_poststratification",
            "description": "Ajustement par post-stratification sur totaux de population.",
            "parameters": {
                "type": "object",
                "properties": {
                    "variables": {"type": "array", "items": {"type": "string"}},
                    "by": {"type": "string"},
                    "population_totals": {"type": "object"},
                },
                "required": ["variables", "by", "population_totals"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_raking",
            "description": "Ajustement par raking (IPF) sur marges de population.",
            "parameters": {
                "type": "object",
                "properties": {
                    "variables": {"type": "array", "items": {"type": "string"}},
                    "margins": {"type": "object"},
                },
                "required": ["variables", "margins"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_calibration",
            "description": "Calibration des poids de sondage sur totaux de population.",
            "parameters": {
                "type": "object",
                "properties": {
                    "variables": {"type": "array", "items": {"type": "string"}},
                    "population_totals": {"type": "object"},
                    "method": {"type": "string"},
                },
                "required": ["variables", "population_totals"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_aft",
            "description": "Modèle de survie paramétrique accéléré (AFT).",
            "parameters": {
                "type": "object",
                "properties": {
                    "time_col": {"type": "string"},
                    "event_col": {"type": "string"},
                    "predictors": {"type": "array", "items": {"type": "string"}},
                    "distribution": {"type": "string"},
                },
                "required": ["time_col", "event_col", "predictors"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_cumulative_incidence",
            "description": "Incidence cumulée en risques concurrents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "time_col": {"type": "string"},
                    "event_col": {"type": "string"},
                    "event_of_interest": {"type": "integer"},
                    "group_col": {"type": ["string", "null"]},
                },
                "required": ["time_col", "event_col", "event_of_interest"],
            },
        },
    },
]


def _ensure_registry_loaded() -> None:
    """Importe les modules de méthodes pour peupler le registre (best-effort)."""
    import importlib
    import pkgutil

    # Import known top-level packages that register methods
    for pkg_name in (
        "app.statistics", "app.survival", "app.timeseries", "app.econometrics",
        "app.survey", "app.epidemiology", "app.causal", "app.ml",
        "app.education", "app.quality", "app.bayes",
    ):
        try:
            pkg = importlib.import_module(pkg_name)
        except Exception:  # noqa: BLE001, S112
            continue
        # import submodules to trigger registration side-effects
        mod_path = getattr(pkg, "__path__", None)
        if not mod_path:
            continue
        for mod in pkgutil.walk_packages(mod_path, prefix=pkg_name + "."):
            try:
                importlib.import_module(mod.name)
            except Exception:  # noqa: BLE001, S112
                continue


def _build_tool_schemas_from_registry() -> list[dict[str, Any]]:
    """Assemble TOOL_SCHEMAS : utilitaires + schémas générés du registre."""
    _ensure_registry_loaded()
    schemas: list[dict[str, Any]] = list(_UTILITY_TOOL_SCHEMAS)
    seen = {s["function"]["name"] for s in schemas}
    for spec in list_methods():
        name = f"run_{spec.method_id}" if not spec.method_id.startswith("run_") else spec.method_id
        if name in seen:
            continue
        try:
            schemas.append(build_tool_schema(spec.method_id))
            seen.add(name)
        except Exception:  # noqa: BLE001, S112
            # méthode enregistrée mais signature non introspectable: ignorer
            continue
    return schemas


class _LazyToolSchemas(list[dict[str, Any]]):
    _built = False

    def _ensure(self) -> None:
        if self._built:
            return
        self._built = True
        data = _build_tool_schemas_from_registry()
        if data:
            del self[:]
            list.extend(self, data)

    def refresh(self) -> None:
        self._built = False
        self._ensure()

    def __iter__(self):  # type: ignore[override]
        self._ensure()
        return super().__iter__()

    def __len__(self) -> int:
        self._ensure()
        return super().__len__()

    def __getitem__(self, index):  # type: ignore[override]
        self._ensure()
        return super().__getitem__(index)

    def __bool__(self) -> bool:
        self._ensure()
        return list.__len__(self) > 0


TOOL_SCHEMAS: list[dict[str, Any]] = _LazyToolSchemas()  # type: ignore[assignment]


def _available_tool_names() -> list[str]:
    return [schema["function"]["name"] for schema in TOOL_SCHEMAS]

# Liste des outils qui nécessitent impérativement un DataFrame
_TOOLS_REQUIRING_DF = [
    "run_chi_square",
    "run_t_test",
    "run_anova",
    "run_linear_regression",
    "run_logistic_regression",
    "run_multinomial_logistic_regression",
    "run_firth_logistic",
    "check_multicollinearity",
    "check_sample_size",
    "run_kaplan_meier",
    "run_logrank_test",
    "run_cox_ph",
    "run_aft",
    "run_cumulative_incidence",
    "run_weibull_reliability",
    "run_cox_frailty",
    "run_stl_decomposition",
    "run_holt_winters",
    "run_adf_test",
    "run_kpss_test",
    "run_cointegration_test",
    "run_granger_causality",
    "run_arima",
    "run_var",
    "run_vecm",
    "run_garch",
    "run_local_level_model",
    "run_unobserved_components",
    "run_forecast_series",
    "run_backtest",
    "run_panel_fixed_effects",
    "run_panel_random_effects",
    "run_first_difference",
    "run_hausman_test",
    "run_iv_2sls",
    "run_iv_liml",
    "run_iv_gmm",
    "run_tobit",
    "run_heckman",
    "run_dynamic_panel_gmm",
    "run_survey_mean",
    "run_survey_total",
    "run_survey_proportion",
    "run_survey_crosstab",
    "run_survey_glm",
    "run_poststratification",
    "run_raking",
    "run_calibration",
    "run_meta_analysis",
    "run_egger_test",
    "run_trim_and_fill",
    "run_meta_regression",
]


def _validate_survival_roles_if_available(
    data_dictionary: Any | None,
    required_roles: dict[str, str | tuple[str, ...]],
) -> None:
    """Valide les rôles de survie lorsque l'appelant fournit un dictionnaire."""
    if data_dictionary is None:
        return
    from app.survival.validation import validate_survival_roles

    validate_survival_roles(data_dictionary, required_roles)


def _json_type_for_annotation(annotation: Any) -> dict[str, Any]:

    if annotation in (str, "str"):
        return {"type": "string"}
    if annotation in (int, "int"):
        return {"type": "integer"}
    if annotation in (float, "float"):
        return {"type": "number"}
    if annotation in (bool, "bool"):
        return {"type": "boolean"}
    origin = getattr(annotation, "__origin__", None)
    args = getattr(annotation, "__args__", ())
    if origin is list:
        return {"type": "array", "items": {"type": "string"}}
    if str(annotation).startswith("list[") or str(annotation).startswith("typing.List"):
        inner = args[0] if args else str
        if inner in (str, "str"):
            return {"type": "array", "items": {"type": "string"}}
        return {"type": "array", "items": {"type": "number"}}
    if origin is dict:
        return {"type": "object"}
    # Optional[X]
    if origin is not None and str(origin).endswith("Union"):
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            schema = _json_type_for_annotation(non_none[0])
            t = schema.get("type")
            if isinstance(t, str):
                schema["type"] = [t, "null"]
            return schema
    return {"type": "string"}


def build_tool_schema(method_id: str) -> dict[str, Any]:
    # Genere le schema JSON tool-calling depuis MethodSpec + signature.
    import inspect

    try:
        spec, func = get_method(method_id)
    except KeyError:
        spec, func = get_method(f"run_{method_id}")
    sig = inspect.signature(func)
    properties: dict[str, Any] = {}
    required: list[str] = []
    for name, param in sig.parameters.items():
        if name in {"df", "data_dictionary"}:
            continue
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        schema = _json_type_for_annotation(param.annotation)
        schema["description"] = f"Paramètre {name} pour {spec.label_fr}."
        properties[name] = schema
        if param.default is inspect._empty:
            required.append(name)
    return {
        "type": "function",
        "function": {
            "name": f"run_{spec.method_id}" if not spec.method_id.startswith("run_") else spec.method_id,
            "description": f"{spec.label_fr} ({spec.family}).",
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }




def get_tool_schema(method_id: str) -> dict[str, Any] | None:
    """Point d'entrée planner (étape 2): schéma détaillé d'une seule méthode."""
    candidates = {method_id, f"run_{method_id}", f"check_{method_id}"}
    for schema in TOOL_SCHEMAS:
        name = schema.get("function", {}).get("name")
        if name in candidates:
            return schema
    try:
        return build_tool_schema(method_id)
    except Exception:  # noqa: BLE001
        return None
# ──────────────────────────────────────────────────────────────────────
# Point d'entrée unique pour l'exécution d'outils
# ──────────────────────────────────────────────────────────────────────
def execute_tool(
    name: str,
    arguments: dict[str, Any],
    df: pd.DataFrame | None = None,
    result: AnalysisResult | None = None,
    data_dictionary: Any | None = None,
) -> AnalysisResult | str | list:
    """Route vers la bonne fonction selon le nom de l'outil.

    C'est le SEUL point d'entrée par lequel l'AI Layer déclenche un calcul.
    Le LLM ne manipule que des noms de variables, jamais les données elles-mêmes.

    Args:
        name: Nom de l'outil (ex: 'run_linear_regression', 'generate_report').
        arguments: Dictionnaire des arguments structurés selon TOOL_SCHEMAS.
        df: DataFrame contenant les données (requis pour les outils statistiques).
        result: AnalysisResult (requis pour generate_report).
        data_dictionary: Dictionnaire de données (optionnel, pour contexte).

    Returns:
        AnalysisResult pour les méthodes statistiques,
        str pour generate_report,
        list pour les checks de diagnostics.

    Raises:
        ValueError: Si l'outil est inconnu ou si les arguments requis sont manquants.
    """
    # ── Garde 1 : outils nécessitant un DataFrame ────────────────────
    if df is None and name in _TOOLS_REQUIRING_DF:
        raise ValueError("L'outil nécessite un DataFrame")

    # ── Garde 2 : generate_report nécessite un AnalysisResult ─────────
    if name == "generate_report" and result is None:
        raise ValueError("L'outil nécessite un AnalysisResult")

    # ── Rapports (Phase 4) ───────────────────────────────────────────
    if name == "generate_report":
        from app.reports.generator import generate_report

        assert result is not None
        output_format = arguments.get("output_format", "html")
        return generate_report(result=result, output_format=output_format)

    if df is None:
        raise ValueError(
            f"Outil '{name}' non reconnu. "
            f"Outils disponibles : {', '.join(_available_tool_names())}"
        )

    # ── Tests classiques (Phase 3) ───────────────────────────────────
    if name == "run_chi_square":
        from app.statistics.tests_classiques import run_chi_square

        return run_chi_square(
            df=df,
            var1=arguments["var1"],
            var2=arguments["var2"],
        )

    if name == "run_t_test":
        from app.statistics.tests_classiques import run_t_test

        return run_t_test(
            df=df,
            outcome=arguments["outcome"],
            group=arguments["group"],
        )

    if name == "run_anova":
        from app.statistics.tests_classiques import run_anova

        return run_anova(
            df=df,
            outcome=arguments["outcome"],
            group=arguments["group"],
        )

    # ── Régressions (Phases 3 et 6) ──────────────────────────────────
    if name in ["run_linear_regression", "linear_regression"]:
        from app.statistics.regression import run_linear_regression

        return run_linear_regression(
            df=df,
            outcome=arguments["outcome"],
            predictors=arguments["predictors"],
        )

    if name in ["run_logistic_regression", "logistic_regression"]:
        from app.statistics.regression import run_logistic_regression

        return run_logistic_regression(
            df=df,
            outcome=arguments["outcome"],
            predictors=arguments["predictors"],
            reference_category=arguments.get("reference_category"),
        )

    if name == "run_multinomial_logistic_regression":
        from app.statistics.regression import run_multinomial_logistic_regression

        return run_multinomial_logistic_regression(
            df=df,
            outcome=arguments["outcome"],
            predictors=arguments["predictors"],
        )

    if name == "run_firth_logistic":
        from app.statistics.regression import run_firth_logistic

        return run_firth_logistic(
            df=df,
            outcome=arguments["outcome"],
            predictors=arguments["predictors"],
        )

    # ── Diagnostics (Phase 5) ────────────────────────────────────────
    if name == "check_multicollinearity":
        from app.diagnostics.checks import check_multicollinearity

        return check_multicollinearity(
            df=df,
            predictors=arguments["predictors"],
        )

    if name == "check_sample_size":
        from app.diagnostics.checks import check_sample_size

        return check_sample_size(
            df=df,
            method=arguments["method"],
            n_predictors=arguments["n_predictors"],
        )

    # ── Survie et fiabilité (Phase 21) ───────────────────────────────
    if name == "run_kaplan_meier":
        from app.survival.km import run_kaplan_meier

        duration = arguments["duration"]
        event = arguments["event"]
        _validate_survival_roles_if_available(
            data_dictionary, {duration: "duration", event: "event"}
        )
        return run_kaplan_meier(
            df=df,
            duration=duration,
            event=event,
            group=arguments.get("group"),
            confidence_level=arguments.get("confidence_level", 0.95),
        )

    if name == "run_logrank_test":
        from app.survival.km import run_logrank_test

        duration = arguments["duration"]
        event = arguments["event"]
        _validate_survival_roles_if_available(
            data_dictionary, {duration: "duration", event: "event"}
        )
        return run_logrank_test(
            df=df,
            duration=duration,
            event=event,
            group=arguments["group"],
        )

    if name == "run_cox_ph":
        from app.survival.cox import run_cox_ph

        duration = arguments["duration"]
        event = arguments["event"]
        _validate_survival_roles_if_available(
            data_dictionary, {duration: "duration", event: "event"}
        )
        return run_cox_ph(
            df=df,
            duration=duration,
            event=event,
            predictors=arguments["predictors"],
            strata=arguments.get("strata"),
            entry=arguments.get("entry"),
            penalizer=arguments.get("penalizer", 0.0),
        )

    if name == "run_aft":
        from app.survival.aft import run_aft

        duration = arguments["duration"]
        event = arguments["event"]
        _validate_survival_roles_if_available(
            data_dictionary, {duration: "duration", event: "event"}
        )
        return run_aft(
            df=df,
            duration=duration,
            event=event,
            predictors=arguments["predictors"],
            distribution=arguments.get("distribution", "weibull"),
            penalizer=arguments.get("penalizer", 0.0),
        )

    if name == "run_cumulative_incidence":
        from app.survival.competing import run_cumulative_incidence

        duration = arguments["duration"]
        event_type = arguments["event_type"]
        _validate_survival_roles_if_available(
            data_dictionary,
            {duration: "duration", event_type: ("event", "event_type")},
        )
        return run_cumulative_incidence(
            df=df,
            duration=duration,
            event_type=event_type,
            event_of_interest=arguments["event_of_interest"],
            group=arguments.get("group"),
        )

    if name == "run_weibull_reliability":
        from app.survival.reliability import run_weibull_reliability

        duration = arguments["duration"]
        event = arguments["event"]
        _validate_survival_roles_if_available(
            data_dictionary, {duration: "duration", event: "event"}
        )
        return run_weibull_reliability(
            df=df,
            duration=duration,
            event=event,
            confidence_level=arguments.get("confidence_level", 0.95),
        )

    if name == "run_cox_frailty":
        from app.survival.frailty import run_cox_frailty

        duration = arguments["duration"]
        event = arguments["event"]
        _validate_survival_roles_if_available(
            data_dictionary, {duration: "duration", event: "event"}
        )
        return run_cox_frailty(
            df=df,
            duration=duration,
            event=event,
            predictors=arguments["predictors"],
            cluster=arguments["cluster"],
            entry=arguments.get("entry"),
        )

    # ── Séries temporelles (Phase 22) ────────────────────────────────
    if name == "run_stl_decomposition":
        from app.timeseries.decomposition import run_stl_decomposition

        return run_stl_decomposition(
            df=df,
            time=arguments["time"],
            value=arguments["value"],
            period=arguments["period"],
        )

    if name == "run_holt_winters":
        from app.timeseries.decomposition import run_holt_winters

        return run_holt_winters(
            df=df,
            time=arguments["time"],
            value=arguments["value"],
            seasonal_periods=arguments.get("seasonal_periods"),
            trend=arguments.get("trend", "add"),
            seasonal=arguments.get("seasonal", "add"),
        )

    if name == "run_adf_test":
        from app.timeseries.stationarity import run_adf_test

        return run_adf_test(
            df=df,
            time=arguments["time"],
            value=arguments["value"],
            regression=arguments.get("regression", "c"),
            maxlag=arguments.get("maxlag"),
            autolag=arguments.get("autolag", "AIC"),
        )

    if name == "run_kpss_test":
        from app.timeseries.stationarity import run_kpss_test

        return run_kpss_test(
            df=df,
            time=arguments["time"],
            value=arguments["value"],
            regression=arguments.get("regression", "c"),
            nlags=arguments.get("nlags", "auto"),
        )

    if name == "run_cointegration_test":
        from app.timeseries.stationarity import run_cointegration_test

        return run_cointegration_test(
            df=df,
            time=arguments["time"],
            variables=arguments["variables"],
            method=arguments.get("method", "auto"),
            trend=arguments.get("trend", "c"),
            maxlag=arguments.get("maxlag"),
            autolag=arguments.get("autolag", "aic"),
            k_ar_diff=arguments.get("k_ar_diff", 1),
        )

    if name == "run_granger_causality":
        from app.timeseries.stationarity import run_granger_causality

        return run_granger_causality(
            df=df,
            time=arguments["time"],
            cause=arguments["cause"],
            effect=arguments["effect"],
            max_lag=arguments["max_lag"],
        )

    if name == "run_arima":
        from app.timeseries.arima import run_arima

        return run_arima(
            df=df,
            time=arguments["time"],
            value=arguments["value"],
            order=arguments.get("order"),
            seasonal_order=arguments.get("seasonal_order"),
            exog=arguments.get("exog"),
        )

    if name == "run_var":
        from app.timeseries.var import run_var

        return run_var(
            df=df,
            time=arguments["time"],
            variables=arguments["variables"],
            max_lag=arguments["max_lag"],
        )

    if name == "run_vecm":
        from app.timeseries.var import run_vecm

        return run_vecm(
            df=df,
            time=arguments["time"],
            variables=arguments["variables"],
            coint_rank=arguments["coint_rank"],
            k_ar_diff=arguments["k_ar_diff"],
        )

    if name == "run_garch":
        from app.timeseries.garch import run_garch

        return run_garch(
            df=df,
            time=arguments["time"],
            value=arguments["value"],
            p=arguments.get("p", 1),
            q=arguments.get("q", 1),
            mean=arguments.get("mean", "Constant"),
            dist=arguments.get("dist", "normal"),
        )

    if name == "run_local_level_model":
        from app.timeseries.statespace import run_local_level_model

        return run_local_level_model(
            df=df,
            time=arguments["time"],
            value=arguments["value"],
        )

    if name == "run_unobserved_components":
        from app.timeseries.statespace import run_unobserved_components

        return run_unobserved_components(
            df=df,
            time=arguments["time"],
            value=arguments["value"],
            level=arguments.get("level", "local level"),
            trend=arguments.get("trend", False),
            seasonal=arguments.get("seasonal"),
        )

    if name == "run_forecast_series":
        from app.timeseries.forecast import forecast_series

        return forecast_series(
            {
                "df": df,
                "time": arguments["time"],
                "value": arguments["value"],
                "model": arguments.get("model", "arima"),
                "model_params": arguments.get("model_params"),
            },
            horizon=arguments.get("horizon", 12),
        )

    if name == "run_backtest":
        from app.timeseries.forecast import run_backtest

        return run_backtest(
            df=df,
            time=arguments["time"],
            value=arguments["value"],
            model=arguments["model"],
            initial_window=arguments["initial_window"],
            horizon=arguments["horizon"],
            step=arguments["step"],
            model_params=arguments.get("model_params"),
        )

    if name == "run_panel_fixed_effects":
        from app.econometrics.panel import run_panel_fixed_effects

        return run_panel_fixed_effects(
            df=df,
            entity=arguments["entity"],
            time=arguments["time"],
            outcome=arguments["outcome"],
            predictors=arguments["predictors"],
            cov_type=arguments.get("cov_type", "unadjusted"),
            cluster_entity=bool(arguments.get("cluster_entity", False)),
        )

    if name == "run_panel_random_effects":
        from app.econometrics.panel import run_panel_random_effects

        return run_panel_random_effects(
            df=df,
            entity=arguments["entity"],
            time=arguments["time"],
            outcome=arguments["outcome"],
            predictors=arguments["predictors"],
            cov_type=arguments.get("cov_type", "unadjusted"),
            cluster_entity=bool(arguments.get("cluster_entity", False)),
        )

    if name == "run_first_difference":
        from app.econometrics.panel import run_first_difference

        return run_first_difference(
            df=df,
            entity=arguments["entity"],
            time=arguments["time"],
            outcome=arguments["outcome"],
            predictors=arguments["predictors"],
            cov_type=arguments.get("cov_type", "unadjusted"),
            cluster_entity=bool(arguments.get("cluster_entity", False)),
        )

    if name == "run_hausman_test":
        from app.econometrics.panel import run_hausman_test

        return run_hausman_test(
            df=df,
            entity=arguments["entity"],
            time=arguments["time"],
            outcome=arguments["outcome"],
            predictors=arguments["predictors"],
        )

    if name == "run_iv_2sls":
        from app.econometrics.iv import run_iv_2sls
        return run_iv_2sls(
            df=df,
            outcome=arguments["outcome"],
            endogenous=arguments["endogenous"],
            instruments=arguments["instruments"],
            exogenous=arguments.get("exogenous"),
            cov_type=arguments.get("cov_type", "robust"),
            add_constant=bool(arguments.get("add_constant", True)),
        )

    if name == "run_iv_liml":
        from app.econometrics.iv import run_iv_liml
        return run_iv_liml(
            df=df,
            outcome=arguments["outcome"],
            endogenous=arguments["endogenous"],
            instruments=arguments["instruments"],
            exogenous=arguments.get("exogenous"),
            cov_type=arguments.get("cov_type", "robust"),
            add_constant=bool(arguments.get("add_constant", True)),
        )

    if name == "run_iv_gmm":
        from app.econometrics.iv import run_iv_gmm
        return run_iv_gmm(
            df=df,
            outcome=arguments["outcome"],
            endogenous=arguments["endogenous"],
            instruments=arguments["instruments"],
            exogenous=arguments.get("exogenous"),
            cov_type=arguments.get("cov_type", "robust"),
            add_constant=bool(arguments.get("add_constant", True)),
        )

    if name == "run_tobit":
        from app.econometrics.r_models import run_tobit
        return run_tobit(
            df=df,
            outcome=arguments["outcome"],
            predictors=arguments["predictors"],
            left=float(arguments.get("left", 0.0)),
            right=arguments.get("right"),
        )

    if name == "run_heckman":
        from app.econometrics.r_models import run_heckman
        return run_heckman(
            df=df,
            selection_outcome=arguments["selection_outcome"],
            selection_predictors=arguments["selection_predictors"],
            outcome=arguments["outcome"],
            outcome_predictors=arguments["outcome_predictors"],
            method=arguments.get("method", "2step"),
        )

    if name == "run_dynamic_panel_gmm":
        from app.econometrics.r_models import run_dynamic_panel_gmm
        return run_dynamic_panel_gmm(
            df=df,
            entity=arguments["entity"],
            time=arguments["time"],
            outcome=arguments["outcome"],
            predictors=arguments.get("predictors", []),
            lags=int(arguments.get("lags", 1)),
            transformation=arguments.get("transformation", "d"),
            model=arguments.get("model", "twosteps"),
            effect=arguments.get("effect", "individual"),
        )

    # ── Enquêtes (Phase 23 T23.2) ────────────────────────────────────
    if name in {
        "run_survey_mean",
        "run_survey_total",
        "run_survey_proportion",
        "run_survey_crosstab",
    }:
        from app.survey.design import SurveyDesign

        survey_design = SurveyDesign(
            weight=arguments.get("weight"),
            strata=arguments.get("strata"),
            cluster=arguments.get("cluster"),
            fpc=arguments.get("fpc"),
            nest=bool(arguments.get("nest", False)),
            domain=arguments.get("domain"),
        )
        variance_method = arguments.get("variance_method", "taylor")
        replicates = arguments.get("replicates")
        if name == "run_survey_mean":
            from app.survey.estimates import run_survey_mean

            return run_survey_mean(
                df=df,
                design=survey_design,
                variable=arguments["variable"],
                domain=arguments.get("domain"),
                variance_method=variance_method,
                replicates=replicates,
            )
        if name == "run_survey_total":
            from app.survey.estimates import run_survey_total

            return run_survey_total(
                df=df,
                design=survey_design,
                variable=arguments["variable"],
                domain=arguments.get("domain"),
                variance_method=variance_method,
                replicates=replicates,
            )
        if name == "run_survey_proportion":
            from app.survey.estimates import run_survey_proportion

            return run_survey_proportion(
                df=df,
                design=survey_design,
                variable=arguments["variable"],
                level=arguments.get("level"),
                domain=arguments.get("domain"),
                variance_method=variance_method,
                replicates=replicates,
            )
        from app.survey.estimates import run_survey_crosstab

        return run_survey_crosstab(
            df=df,
            design=survey_design,
            row_variable=arguments["row_variable"],
            col_variable=arguments["col_variable"],
            domain=arguments.get("domain"),
            variance_method=variance_method,
            replicates=replicates,
        )

    if name == "run_survey_glm":
        from app.survey.design import SurveyDesign
        from app.survey.models import run_survey_glm

        survey_design = SurveyDesign(
            weight=arguments.get("weight"),
            strata=arguments.get("strata"),
            cluster=arguments.get("cluster"),
            fpc=arguments.get("fpc"),
            nest=bool(arguments.get("nest", False)),
        )
        return run_survey_glm(
            df=df,
            design=survey_design,
            outcome=arguments["outcome"],
            predictors=arguments["predictors"],
            family=arguments.get("family", "gaussian"),
        )

    # ── Biais de publication / méta-régression (Phase 23 T23.7) ──────
    if name == "run_egger_test":
        from app.meta.bias import run_egger_test
        return run_egger_test(df=df, effect=arguments["effect"], variance=arguments.get("variance"), se=arguments.get("se"), study_labels=arguments["study_labels"], method=arguments.get("method", "REML"))
    if name == "run_trim_and_fill":
        from app.meta.bias import run_trim_and_fill
        return run_trim_and_fill(df=df, effect=arguments["effect"], variance=arguments.get("variance"), se=arguments.get("se"), study_labels=arguments["study_labels"], method=arguments.get("method", "REML"))
    if name == "run_meta_regression":
        from app.meta.bias import run_meta_regression
        return run_meta_regression(df=df, effect=arguments["effect"], moderators=arguments["moderators"], variance=arguments.get("variance"), se=arguments.get("se"), study_labels=arguments["study_labels"], method=arguments.get("method", "REML"))

    # ── Méta-analyse (Phase 23 T23.6) ────────────────────────────────
    if name == "run_meta_analysis":
        from app.meta.meta_analysis import run_meta_analysis

        return run_meta_analysis(
            df=df,
            effect=arguments["effect"],
            variance=arguments.get("variance"),
            se=arguments.get("se"),
            study_labels=arguments["study_labels"],
            model=arguments.get("model", "random"),
            method=arguments.get("method", "REML"),
        )

    # ── Calibration des poids (Phase 23 T23.4) ───────────────────────
    if name in {
        "run_poststratification",
        "run_raking",
        "run_calibration",
    }:
        from app.survey.calibration import (
            run_calibration,
            run_poststratification,
            run_raking,
        )
        from app.survey.design import SurveyDesign

        survey_design = SurveyDesign(
            weight=arguments.get("weight"),
            strata=arguments.get("strata"),
            cluster=arguments.get("cluster"),
            fpc=arguments.get("fpc"),
            nest=bool(arguments.get("nest", False)),
        )
        if name == "run_poststratification":
            return run_poststratification(
                df=df,
                design=survey_design,
                strata=arguments["strata_variables"],
                population=arguments["population"],
                partial=bool(arguments.get("partial", False)),
            )
        if name == "run_raking":
            return run_raking(
                df=df,
                design=survey_design,
                margins=arguments["margins"],
                max_iterations=int(arguments.get("max_iterations", 10)),
                epsilon=float(arguments.get("epsilon", 1.0)),
            )
        return run_calibration(
            df=df,
            design=survey_design,
            variables=arguments["variables"],
            population_totals=arguments["population_totals"],
            method=arguments.get("method", "linear"),
            population_size=arguments.get("population_size"),
            bounds=arguments.get("bounds"),
            max_iterations=int(arguments.get("max_iterations", 50)),
            epsilon=float(arguments.get("epsilon", 1e-7)),
        )

    # ── Fallback registre (T27.2) ────────────────────────────────────
    method_id = name.removeprefix("run_").removeprefix("check_")
    func = None
    for candidate in (method_id, name):
        try:
            _spec, func = get_method(candidate)
            break
        except KeyError:
            continue
    if func is not None:
        if df is None:
            raise ValueError("L'outil nécessite un DataFrame")
        call_args = dict(arguments)
        # Compat: certains outils historiques utilisent des noms différents
        return func(df=df, **call_args)

    # ── Fallback (outil inconnu) ─────────────────────────────────────
    raise ValueError(
        f"Outil '{name}' non reconnu. "
        f"Outils disponibles : {', '.join(_available_tool_names())}"
    )