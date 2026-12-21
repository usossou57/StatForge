"""Estimations pondérées pour enquêtes (Phase 23 T23.2).

Les calculs sont délégués à R via le pont ``call_r_script_with_data``
(package ``survey``) :

- ``run_survey_mean`` : moyenne pondérée (``survey::svymean``) ;
- ``run_survey_total`` : total pondéré (``survey::svytotal``) ;
- ``run_survey_proportion`` : proportion pondérée (``survey::svymean`` sur
  indicatrice 0/1) ;
- ``run_survey_crosstab`` : proportions croisées pondérées par cellule.

Chaque fonction accepte ``domain`` pour les sous-populations (estimations de
domaine via ``survey::svyby``). Les effets de plan (``deff``) sont retournés
dans ``model_metrics`` et un diagnostic ``HIGH_DESIGN_EFFECT`` est produit si
``deff > 2`` (seuil fixé par la spécification V2, T23.2 ; heuristique usuelle
de Kish : un deff supérieur à 2 traduit une inflation de variance > 100 %).
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from app.diagnostics.models import DiagnosticFinding, Severity
from app.errors import InvalidMethodInputError, StatisticalIDEError
from app.r_bridge.bridge import call_r_script_with_data
from app.results.codegen import register_codegen
from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, register_method
from app.survey.design import (
    NONPOSITIVE_WEIGHTS,
    SurveyDesign,
    validate_survey_design,
)
from app.survey.variance import (
    DEFAULT_VARIANCE_METHOD,
    build_variance_spec,
)

# Seuil de diagnostic HIGH_DESIGN_EFFECT : spécification V2, T23.2.
HIGH_DESIGN_EFFECT_THRESHOLD = 2.0

_SURVEY_ASSUMPTIONS = [
    "Plan de sondage correctement déclaré (poids, strates, grappes)",
    "Échantillonnage probabiliste",
    "Variables observées sans erreur de mesure systématique",
]

SURVEY_MEAN_SPEC = MethodSpec(
    method_id="survey_mean",
    label_fr="Moyenne pondérée (enquête)",
    family="survey",
    engine="r",
    outcome_types=["continuous"],
    predictor_types=[],
    min_sample_size=2,
    assumptions=_SURVEY_ASSUMPTIONS,
    reference_impl="survey::svymean",
    r_reference="survey::svymean",
    phase=23,
    extra=None,
    default_params={"domain": None},
)

SURVEY_TOTAL_SPEC = MethodSpec(
    method_id="survey_total",
    label_fr="Total pondéré (enquête)",
    family="survey",
    engine="r",
    outcome_types=["continuous"],
    predictor_types=[],
    min_sample_size=2,
    assumptions=_SURVEY_ASSUMPTIONS,
    reference_impl="survey::svytotal",
    r_reference="survey::svytotal",
    phase=23,
    extra=None,
    default_params={"domain": None},
)

SURVEY_PROPORTION_SPEC = MethodSpec(
    method_id="survey_proportion",
    label_fr="Proportion pondérée (enquête)",
    family="survey",
    engine="r",
    outcome_types=["binary", "categorical"],
    predictor_types=[],
    min_sample_size=2,
    assumptions=_SURVEY_ASSUMPTIONS,
    reference_impl="survey::svymean (indicatrice 0/1)",
    r_reference="survey::svymean",
    phase=23,
    extra=None,
    default_params={"domain": None, "level": None},
)

SURVEY_CROSSTAB_SPEC = MethodSpec(
    method_id="survey_crosstab",
    label_fr="Table croisée pondérée (enquête)",
    family="survey",
    engine="r",
    outcome_types=["categorical"],
    predictor_types=["categorical"],
    min_sample_size=2,
    assumptions=_SURVEY_ASSUMPTIONS,
    reference_impl="survey::svymean (proportions par cellule) / survey::svyby",
    r_reference="survey::svymean",
    phase=23,
    extra=None,
    default_params={"domain": None},
)

_CELL_SEPARATOR = "\x1f"


def _ensure_non_empty_name(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise InvalidMethodInputError(
            f"Le paramètre '{name}' doit être une chaîne non vide."
        )
    return value


def _ensure_column(df: pd.DataFrame, column: str, role: str = "variable") -> None:
    if column not in df.columns:
        raise InvalidMethodInputError(
            f"Colonne {role} '{column}' absente des données."
        )


def _resolve_effective_domain(
    design: SurveyDesign, domain: str | None
) -> str | None:
    if not isinstance(design, SurveyDesign):
        raise InvalidMethodInputError(
            "Le paramètre 'design' doit être une instance de SurveyDesign."
        )
    effective = domain if domain is not None else design.domain
    if effective is not None:
        effective = _ensure_non_empty_name(effective, "domain")
    return effective


def _design_to_dict(design: SurveyDesign) -> dict[str, Any]:
    return {
        "weight": design.weight,
        "strata": design.strata,
        "cluster": design.cluster,
        "fpc": design.fpc,
        "nest": bool(design.nest),
    }


def _design_variables(design: SurveyDesign, domain: str | None) -> dict[str, dict[str, str]]:
    variables: dict[str, dict[str, str]] = {}
    if design.weight is not None:
        variables[design.weight] = {"role": "weight"}
    if design.strata is not None:
        variables[design.strata] = {"role": "strata"}
    if design.cluster is not None:
        variables[design.cluster] = {"role": "cluster"}
    if design.fpc is not None:
        variables[design.fpc] = {"role": "fpc"}
    if domain is not None:
        variables[domain] = {"role": "domain"}
    return variables


def _prepare_survey_data(
    df: pd.DataFrame,
    design: SurveyDesign,
    required_variables: list[str],
    domain: str | None,
) -> tuple[pd.DataFrame, list[DiagnosticFinding], list[str], list[str]]:
    """Valide et nettoie les données pour une estimation pondérée."""
    if not isinstance(df, pd.DataFrame):
        raise InvalidMethodInputError(
            "Le paramètre 'df' doit être un pandas DataFrame."
        )
    if not isinstance(design, SurveyDesign):
        raise InvalidMethodInputError(
            "Le paramètre 'design' doit être une instance de SurveyDesign."
        )
    for variable in required_variables:
        _ensure_column(df, variable)

    findings = validate_survey_design(df, design)
    for finding in findings:
        if finding.code == NONPOSITIVE_WEIGHTS:
            raise InvalidMethodInputError(finding.message)

    columns: list[str] = list(required_variables)
    for col in (
        design.weight,
        design.strata,
        design.cluster,
        design.fpc,
        domain,
    ):
        if col is not None and col not in columns:
            columns.append(col)
    for col in columns:
        _ensure_column(df, col)

    clean = df[columns].dropna().reset_index(drop=True)
    if len(clean) < 2:
        raise InvalidMethodInputError(
            "Pas assez d'observations valides pour l'estimation (minimum 2)."
        )

    preprocessing: list[str] = []
    execution_log: list[str] = []
    n_dropped = len(df) - len(clean)
    if n_dropped > 0:
        message = f"Suppression de {n_dropped} lignes avec valeurs manquantes."
        preprocessing.append(message)
        execution_log.append(message)

    return clean, findings, preprocessing, execution_log


def _unique_column(columns: pd.Index, base: str) -> str:
    name = base
    suffix = 0
    while name in columns:
        suffix += 1
        name = f"{base}_{suffix}"
    return name


def _resolve_proportion_level(
    clean: pd.DataFrame, variable: str, level: Any
) -> tuple[Any, str]:
    values = clean[variable].dropna()
    if level is None:
        if pd.api.types.is_bool_dtype(values):
            level = True
        elif pd.api.types.is_numeric_dtype(values):
            unique_values = set(values.unique().tolist())
            if unique_values <= {0, 1}:
                if not bool((values == 1).any()):
                    raise InvalidMethodInputError(
                        f"La variable '{variable}' ne contient aucune valeur égale à 1."
                    )
                level = 1
            else:
                raise InvalidMethodInputError(
                    f"Précisez 'level' pour la variable '{variable}' (non binaire 0/1)."
                )
        else:
            raise InvalidMethodInputError(
                f"Précisez 'level' pour la variable catégorielle '{variable}'."
            )

    matched: Any | None = None
    for candidate in pd.unique(values):
        if candidate == level or str(candidate) == str(level):
            matched = candidate
            break
    if matched is None:
        raise InvalidMethodInputError(
            f"Le niveau '{level}' est absent de la variable '{variable}'."
        )
    return matched, str(matched)


def _finite_or_none(value: Any) -> float | None:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _extract_rows(raw: dict[str, Any], method: str) -> list[dict[str, Any]]:
    if raw.get("error"):
        raise StatisticalIDEError(f"Erreur R ({method}) : {raw['error']}")
    rows = raw.get("rows") or []
    if isinstance(rows, dict):
        rows = [rows]
    return [row for row in rows if isinstance(row, dict)]


def _build_result(
    *,
    spec: MethodSpec,
    statistic: str,
    raw: dict[str, Any],
    df_clean: pd.DataFrame,
    design: SurveyDesign,
    domain: str | None,
    variables: dict[str, dict[str, str]],
    preprocessing: list[str],
    execution_log: list[str],
    findings: list[DiagnosticFinding],
    variance_spec: dict[str, Any] | None = None,
    extra_metrics: dict[str, Any] | None = None,
    generated_code: str = "",
) -> AnalysisResult:
    rows = _extract_rows(raw, spec.method_id)

    estimates: dict[str, float] = {}
    standard_errors: dict[str, float] = {}
    confidence_intervals: dict[str, tuple[float, float]] = {}
    deff_by_key: dict[str, float | None] = {}
    table_rows: list[dict[str, Any]] = []

    for row in rows:
        key = str(row.get("key"))
        estimate = _finite_or_none(row.get("estimate"))
        se = _finite_or_none(row.get("se"))
        ci_lower = _finite_or_none(row.get("ci_lower"))
        ci_upper = _finite_or_none(row.get("ci_upper"))
        deff = _finite_or_none(row.get("deff"))
        if estimate is None or se is None:
            continue
        estimates[key] = estimate
        standard_errors[key] = se
        if ci_lower is not None and ci_upper is not None:
            confidence_intervals[key] = (ci_lower, ci_upper)
        deff_by_key[key] = deff

        table_row: dict[str, Any] = {
            "key": key,
            "estimate": estimate,
            "se": se,
            "ci_lower": ci_lower,
            "ci_upper": ci_upper,
            "deff": deff,
        }
        for field in ("domain", "row", "col"):
            value = row.get(field)
            if value is not None and str(value) != "None":
                table_row[field] = str(value)
        table_rows.append(table_row)

    if not estimates:
        raise StatisticalIDEError(
            f"Le script R ({spec.method_id}) n'a retourné aucune estimation."
        )

    diagnostics: list[DiagnosticFinding] = list(findings)
    finite_deffs = [v for v in deff_by_key.values() if v is not None]
    max_deff = max(finite_deffs) if finite_deffs else None
    affected = {
        key: deff
        for key, deff in deff_by_key.items()
        if deff is not None and deff > HIGH_DESIGN_EFFECT_THRESHOLD
    }
    if affected:
        diagnostics.append(
            DiagnosticFinding(
                code="HIGH_DESIGN_EFFECT",
                severity=Severity.WARNING,
                message=(
                    "Effet de plan de sondage élevé (deff > 2) pour "
                    f"{len(affected)} estimation(s) : l'inflation de variance "
                    "dépasse 100 %, ce qui réduit fortement la précision "
                    "effective de l'estimation."
                ),
                details={
                    "threshold": HIGH_DESIGN_EFFECT_THRESHOLD,
                    "deff": affected,
                    "max_deff": max_deff,
                    "source": "Spécification V2, T23.2 (seuil deff > 2)",
                },
            )
        )

    variance_info = variance_spec or {"method": DEFAULT_VARIANCE_METHOD}
    raw_variance = raw.get("variance")
    if isinstance(raw_variance, dict):
        variance_info = {**variance_info, **raw_variance}

    model_metrics: dict[str, Any] = {
        "method_family": spec.family,
        "statistic": statistic,
        "n_obs_used": int(raw.get("n_obs", len(df_clean))),
        "design": _design_to_dict(design),
        "variance_method": variance_info.get("method", DEFAULT_VARIANCE_METHOD),
        "variance": variance_info,
        "deff": deff_by_key,
        "max_deff": max_deff,
        "deff_threshold": HIGH_DESIGN_EFFECT_THRESHOLD,
        "tables": {"estimates": table_rows},
    }
    if extra_metrics:
        model_metrics.update(extra_metrics)

    variance_label = model_metrics["variance_method"]
    execution_log.append(
        f"Estimation '{statistic}' (survey, R, variance={variance_label}) calculée sur "
        f"{model_metrics['n_obs_used']} observations."
    )

    return AnalysisResult(
        method=spec.method_id,
        dataset_id="",
        variables=variables,
        sample_size=model_metrics["n_obs_used"],
        preprocessing=preprocessing,
        estimates=estimates,
        standard_errors=standard_errors,
        confidence_intervals=confidence_intervals,
        p_values={},
        model_metrics=model_metrics,
        diagnostics=diagnostics,
        warnings=[],
        assumptions_checked=list(spec.assumptions),
        generated_code=generated_code,
        execution_log=execution_log,
        software_versions={
            "r": raw.get("r_version"),
            "survey": raw.get("survey_version"),
            "pandas": pd.__version__,
        },
    )


def _design_params_payload(design: SurveyDesign) -> dict[str, Any]:
    return _design_to_dict(design)


def run_survey_mean(
    df: pd.DataFrame,
    design: SurveyDesign,
    variable: str,
    domain: str | None = None,
    variance_method: str = DEFAULT_VARIANCE_METHOD,
    replicates: int | None = None,
) -> AnalysisResult:
    """Calcule une moyenne pondérée (et son deff) via ``survey::svymean``.

    Args:
        df: Données de l'enquête.
        design: Plan de sondage déclaré.
        variable: Variable numérique dont on estime la moyenne.
        domain: Colonne de sous-population optionnelle (sinon ``design.domain``).
            L'estimation par domaine utilise ``survey::svyby``.
        variance_method: Méthode de variance (``taylor``, ``bootstrap``,
            ``jackknife``).
        replicates: Nombre de répliques pour bootstrap (défaut 200) ou
            jackknife (optionnel).

    Returns:
        ``AnalysisResult`` avec estimations, erreurs standard, IC, deff et
        diagnostic éventuel ``HIGH_DESIGN_EFFECT``.
    """
    variable = _ensure_non_empty_name(variable, "variable")
    effective_domain = _resolve_effective_domain(design, domain)
    variance_spec = build_variance_spec(variance_method, replicates)

    clean, findings, preprocessing, execution_log = _prepare_survey_data(
        df, design, [variable], effective_domain
    )
    if not pd.api.types.is_numeric_dtype(clean[variable]):
        raise InvalidMethodInputError(
            f"La variable '{variable}' doit être numérique pour une moyenne."
        )

    params = {
        "statistic": "mean",
        "variable": variable,
        "domain": effective_domain,
        "design": _design_params_payload(design),
        "variance_method": variance_spec["method"],
        "replicates": variance_spec.get("replicates"),
    }
    raw = call_r_script_with_data("survey_estimates.R", clean, params)
    variables = _design_variables(design, effective_domain)
    variables[variable] = {"role": "variable"}
    code_params = {
        "function": "run_survey_mean",
        "variable": variable,
        "design": _design_to_dict(design),
        "design_domain": design.domain,
        "domain": effective_domain,
        "variance_method": variance_spec["method"],
        "replicates": variance_spec.get("replicates"),
    }
    return _build_result(
        spec=SURVEY_MEAN_SPEC,
        statistic="mean",
        raw=raw,
        df_clean=clean,
        design=design,
        domain=effective_domain,
        variables=variables,
        preprocessing=preprocessing,
        execution_log=execution_log,
        findings=findings,
        variance_spec=variance_spec,
        generated_code=_generate_survey_code(code_params),
    )


def run_survey_total(
    df: pd.DataFrame,
    design: SurveyDesign,
    variable: str,
    domain: str | None = None,
    variance_method: str = DEFAULT_VARIANCE_METHOD,
    replicates: int | None = None,
) -> AnalysisResult:
    """Calcule un total pondéré via ``survey::svytotal``.

    Args:
        df: Données de l'enquête.
        design: Plan de sondage déclaré.
        variable: Variable numérique dont on estime le total.
        domain: Colonne de sous-population optionnelle (sinon ``design.domain``).
        variance_method: Méthode de variance (``taylor``, ``bootstrap``,
            ``jackknife``).
        replicates: Nombre de répliques pour bootstrap (défaut 200) ou
            jackknife (optionnel).

    Returns:
        ``AnalysisResult`` avec estimations, erreurs standard, IC, deff et
        diagnostic éventuel ``HIGH_DESIGN_EFFECT``.
    """
    variable = _ensure_non_empty_name(variable, "variable")
    effective_domain = _resolve_effective_domain(design, domain)
    variance_spec = build_variance_spec(variance_method, replicates)

    clean, findings, preprocessing, execution_log = _prepare_survey_data(
        df, design, [variable], effective_domain
    )
    if not pd.api.types.is_numeric_dtype(clean[variable]):
        raise InvalidMethodInputError(
            f"La variable '{variable}' doit être numérique pour un total."
        )

    params = {
        "statistic": "total",
        "variable": variable,
        "domain": effective_domain,
        "design": _design_params_payload(design),
        "variance_method": variance_spec["method"],
        "replicates": variance_spec.get("replicates"),
    }
    raw = call_r_script_with_data("survey_estimates.R", clean, params)
    variables = _design_variables(design, effective_domain)
    variables[variable] = {"role": "variable"}
    code_params = {
        "function": "run_survey_total",
        "variable": variable,
        "design": _design_to_dict(design),
        "design_domain": design.domain,
        "domain": effective_domain,
        "variance_method": variance_spec["method"],
        "replicates": variance_spec.get("replicates"),
    }
    return _build_result(
        spec=SURVEY_TOTAL_SPEC,
        statistic="total",
        raw=raw,
        df_clean=clean,
        design=design,
        domain=effective_domain,
        variables=variables,
        preprocessing=preprocessing,
        execution_log=execution_log,
        findings=findings,
        variance_spec=variance_spec,
        generated_code=_generate_survey_code(code_params),
    )


def run_survey_proportion(
    df: pd.DataFrame,
    design: SurveyDesign,
    variable: str,
    level: Any | None = None,
    domain: str | None = None,
    variance_method: str = DEFAULT_VARIANCE_METHOD,
    replicates: int | None = None,
) -> AnalysisResult:
    """Calcule une proportion pondérée via ``survey::svymean``.

    Args:
        df: Données de l'enquête.
        design: Plan de sondage déclaré.
        variable: Variable binaire ou catégorielle.
        level: Modalité dont on estime la proportion. Si ``None``, la variable
            doit être booléenne ou binaire 0/1 (proportion de 1/True).
        domain: Colonne de sous-population optionnelle (sinon ``design.domain``).
        variance_method: Méthode de variance (``taylor``, ``bootstrap``,
            ``jackknife``).
        replicates: Nombre de répliques pour bootstrap (défaut 200) ou
            jackknife (optionnel).

    Returns:
        ``AnalysisResult`` avec estimations, erreurs standard, IC, deff et
        diagnostic éventuel ``HIGH_DESIGN_EFFECT``.
    """
    variable = _ensure_non_empty_name(variable, "variable")
    effective_domain = _resolve_effective_domain(design, domain)
    variance_spec = build_variance_spec(variance_method, replicates)

    clean, findings, preprocessing, execution_log = _prepare_survey_data(
        df, design, [variable], effective_domain
    )
    matched_level, level_label = _resolve_proportion_level(clean, variable, level)
    indicator_col = _unique_column(clean.columns, ".survey_indicator")
    clean[indicator_col] = (clean[variable] == matched_level).astype(float)

    params = {
        "statistic": "proportion",
        "variable": variable,
        "domain": effective_domain,
        "design": _design_params_payload(design),
        "indicator": indicator_col,
        "level_label": level_label,
        **variance_spec,
    }
    raw = call_r_script_with_data("survey_estimates.R", clean, params)
    variables = _design_variables(design, effective_domain)
    variables[variable] = {"role": "variable"}
    code_params = {
        "function": "run_survey_proportion",
        "variable": variable,
        "level": matched_level,
        "design": _design_to_dict(design),
        "design_domain": design.domain,
        "domain": effective_domain,
        "variance_method": variance_spec["method"],
        "replicates": variance_spec.get("replicates"),
    }
    return _build_result(
        spec=SURVEY_PROPORTION_SPEC,
        statistic="proportion",
        raw=raw,
        df_clean=clean,
        design=design,
        domain=effective_domain,
        variables=variables,
        preprocessing=preprocessing,
        execution_log=execution_log,
        findings=findings,
        variance_spec=variance_spec,
        extra_metrics={"level": level_label},
        generated_code=_generate_survey_code(code_params),
    )


def run_survey_crosstab(
    df: pd.DataFrame,
    design: SurveyDesign,
    row_variable: str,
    col_variable: str,
    domain: str | None = None,
    variance_method: str = DEFAULT_VARIANCE_METHOD,
    replicates: int | None = None,
) -> AnalysisResult:
    """Calcule une table croisée de proportions pondérées par cellule.

    Args:
        df: Données de l'enquête.
        design: Plan de sondage déclaré.
        row_variable: Variable catégorielle en lignes.
        col_variable: Variable catégorielle en colonnes.
        domain: Colonne de sous-population optionnelle (sinon ``design.domain``).
        variance_method: Méthode de variance (``taylor``, ``bootstrap``,
            ``jackknife``).
        replicates: Nombre de répliques pour bootstrap (défaut 200) ou
            jackknife (optionnel).

    Returns:
        ``AnalysisResult`` avec proportions par cellule, erreurs standard, IC,
        deff et diagnostic éventuel ``HIGH_DESIGN_EFFECT``.
    """
    row_variable = _ensure_non_empty_name(row_variable, "row_variable")
    col_variable = _ensure_non_empty_name(col_variable, "col_variable")
    effective_domain = _resolve_effective_domain(design, domain)
    variance_spec = build_variance_spec(variance_method, replicates)

    clean, findings, preprocessing, execution_log = _prepare_survey_data(
        df, design, [row_variable, col_variable], effective_domain
    )
    cell_col = _unique_column(clean.columns, ".survey_cell")
    clean[cell_col] = (
        clean[row_variable].astype(str)
        + _CELL_SEPARATOR
        + clean[col_variable].astype(str)
    )

    params = {
        "statistic": "crosstab",
        "row_variable": row_variable,
        "col_variable": col_variable,
        "domain": effective_domain,
        "design": _design_params_payload(design),
        "cell": cell_col,
        "sep": _CELL_SEPARATOR,
        **variance_spec,
    }
    raw = call_r_script_with_data("survey_estimates.R", clean, params)
    variables = _design_variables(design, effective_domain)
    variables[row_variable] = {"role": "row_variable"}
    variables[col_variable] = {"role": "col_variable"}
    code_params = {
        "function": "run_survey_crosstab",
        "row_variable": row_variable,
        "col_variable": col_variable,
        "design": _design_to_dict(design),
        "design_domain": design.domain,
        "domain": effective_domain,
        "variance_method": variance_spec["method"],
        "replicates": variance_spec.get("replicates"),
    }
    return _build_result(
        spec=SURVEY_CROSSTAB_SPEC,
        statistic="crosstab",
        raw=raw,
        df_clean=clean,
        design=design,
        domain=effective_domain,
        variables=variables,
        preprocessing=preprocessing,
        execution_log=execution_log,
        findings=findings,
        variance_spec=variance_spec,
        extra_metrics={
            "row_variable": row_variable,
            "col_variable": col_variable,
        },
        generated_code=_generate_survey_code(code_params),
    )


def _generate_survey_code(params: dict[str, Any]) -> str:
    function_name = params.get("function", "run_survey_mean")
    variable = params.get("variable")
    row_variable = params.get("row_variable")
    col_variable = params.get("col_variable")
    level = params.get("level")
    design = params.get("design", {})
    design_domain = params.get("design_domain")
    domain = params.get("domain")
    variance_method = params.get("variance_method", DEFAULT_VARIANCE_METHOD)
    replicates = params.get("replicates")

    design_expr = (
        "SurveyDesign("
        f"weight={design.get('weight')!r}, "
        f"strata={design.get('strata')!r}, "
        f"cluster={design.get('cluster')!r}, "
        f"fpc={design.get('fpc')!r}, "
        f"nest={bool(design.get('nest', False))!r}, "
        f"domain={design_domain!r})"
    )
    variance_args = f", variance_method={variance_method!r}"
    if replicates is not None:
        variance_args += f", replicates={replicates!r}"
    if function_name == "run_survey_crosstab":
        call_args = (
            f"row_variable={row_variable!r}, col_variable={col_variable!r}, "
            f"domain={domain!r}{variance_args}"
        )
    elif function_name == "run_survey_proportion":
        call_args = (
            f"variable={variable!r}, level={level!r}, domain={domain!r}"
            f"{variance_args}"
        )
    else:
        call_args = f"variable={variable!r}, domain={domain!r}{variance_args}"

    return f'''# Estimation pondérée pour enquête (R : package survey)
import pandas as pd
from app.survey.design import SurveyDesign
from app.survey.estimates import {function_name}

df = pd.read_csv("donnees.csv")
design = {design_expr}
result = {function_name}(df, design, {call_args})
print(result.estimates)
'''


register_method(SURVEY_MEAN_SPEC, run_survey_mean)
register_method(SURVEY_TOTAL_SPEC, run_survey_total)
register_method(SURVEY_PROPORTION_SPEC, run_survey_proportion)
register_method(SURVEY_CROSSTAB_SPEC, run_survey_crosstab)
register_codegen(SURVEY_MEAN_SPEC.method_id, _generate_survey_code)
register_codegen(SURVEY_TOTAL_SPEC.method_id, _generate_survey_code)
register_codegen(SURVEY_PROPORTION_SPEC.method_id, _generate_survey_code)
register_codegen(SURVEY_CROSSTAB_SPEC.method_id, _generate_survey_code)
