"""Modèles pour enquêtes (Phase 23 T23.3).

Implémentation de ``run_survey_glm`` via R (``survey::svyglm``), qui ajuste
un GLM en tenant compte du plan de sondage (poids, strates, grappes, fpc).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from app.diagnostics.models import DiagnosticFinding, Severity
from app.errors import InvalidMethodInputError, StatisticalIDEError
from app.r_bridge.bridge import call_r_script_with_data
from app.results.codegen import register_codegen
from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, register_method
from app.survey.design import SurveyDesign
from app.survey.estimates import (
    _design_to_dict,
    _design_variables,
    _ensure_non_empty_name,
    _finite_or_none,
    _prepare_survey_data,
)

SURVEY_GLM_FAMILIES: dict[str, str] = {
    "gaussian": "gaussian",
    "binomial": "binomial",
    "quasibinomial": "quasibinomial",
    "poisson": "poisson",
    "quasipoisson": "quasipoisson",
    "gamma": "Gamma",
    "inverse.gaussian": "inverse.gaussian",
}

SURVEY_GLM_SPEC = MethodSpec(
    method_id="survey_glm",
    label_fr="Modèle linéaire généralisé pour enquête (svyglm)",
    family="survey",
    engine="r",
    outcome_types=["continuous", "binary", "count"],
    predictor_types=["continuous", "categorical"],
    min_sample_size=10,
    assumptions=[
        "Plan de sondage correctement déclaré (poids, strates, grappes)",
        "Échantillonnage probabiliste",
        "Famille et fonction de lien adaptées à la variable réponse",
        "Spécification correcte du modèle linéaire généralisé",
    ],
    reference_impl="survey::svyglm",
    r_reference="survey::svyglm",
    phase=23,
    extra=None,
    default_params={"family": "gaussian"},
)


def _normalize_family(family: str) -> str:
    if not isinstance(family, str) or not family:
        raise InvalidMethodInputError(
            "Le paramètre 'family' doit être une chaîne non vide."
        )
    canonical = SURVEY_GLM_FAMILIES.get(family.lower())
    if canonical is None:
        supported = ", ".join(sorted(SURVEY_GLM_FAMILIES))
        raise InvalidMethodInputError(
            f"Famille GLM non supportée : '{family}'. Familles disponibles : {supported}."
        )
    return canonical


def _validate_outcome_for_family(
    clean: pd.DataFrame, outcome: str, family: str
) -> pd.DataFrame:
    values = clean[outcome]
    if family == "binomial":
        if pd.api.types.is_bool_dtype(values):
            clean = clean.copy()
            clean[outcome] = clean[outcome].astype(int)
            return clean
        if pd.api.types.is_numeric_dtype(values):
            unique_values = set(values.unique().tolist())
            if not unique_values <= {0, 1}:
                raise InvalidMethodInputError(
                    "Pour la famille binomiale, la variable réponse doit être "
                    "binaire (0/1) ou booléenne."
                )
        else:
            if values.nunique(dropna=True) != 2:
                raise InvalidMethodInputError(
                    "Pour la famille binomiale, la variable réponse "
                    "catégorielle doit avoir exactement deux modalités."
                )
        return clean

    if not pd.api.types.is_numeric_dtype(values):
        raise InvalidMethodInputError(
            f"La variable réponse '{outcome}' doit être numérique pour la "
            f"famille '{family}'."
        )
    return clean


def _coefs_from_r(
    raw: dict[str, Any],
) -> tuple[
    dict[str, float],
    dict[str, float],
    dict[str, float],
    dict[str, tuple[float, float]],
]:
    estimates = {
        str(k): float(v)
        for k, v in (raw.get("coefficients") or {}).items()
        if _finite_or_none(v) is not None
    }
    std_errors = {
        str(k): float(v)
        for k, v in (raw.get("standard_errors") or {}).items()
        if _finite_or_none(v) is not None
    }
    p_values = {
        str(k): float(v)
        for k, v in (raw.get("p_values") or {}).items()
        if _finite_or_none(v) is not None
    }
    ci: dict[str, tuple[float, float]] = {}
    for k, v in (raw.get("confidence_intervals") or {}).items():
        if isinstance(v, (list, tuple)) and len(v) == 2:
            lo = _finite_or_none(v[0])
            hi = _finite_or_none(v[1])
            if lo is not None and hi is not None:
                ci[str(k)] = (lo, hi)
    return estimates, std_errors, p_values, ci


def run_survey_glm(
    df: pd.DataFrame,
    design: SurveyDesign,
    outcome: str,
    predictors: list[str],
    family: str = "gaussian",
) -> AnalysisResult:
    """Ajuste un GLM pondéré pour enquête via ``survey::svyglm`` (R).

    Args:
        df: Données de l'enquête.
        design: Plan de sondage déclaré.
        outcome: Variable réponse.
        predictors: Liste des variables explicatives (numériques ou
            catégorielles ; les chaînes sont converties en facteurs dans R).
        family: Famille GLM : ``gaussian``, ``binomial``, ``quasibinomial``,
            ``poisson``, ``quasipoisson``, ``gamma`` ou ``inverse.gaussian``.

    Returns:
        ``AnalysisResult`` avec coefficients, erreurs standard, IC, p-values,
        déviance, AIC, dispersion et diagnostics.
    """
    outcome = _ensure_non_empty_name(outcome, "outcome")
    if not isinstance(predictors, (list, tuple)) or len(predictors) == 0:
        raise InvalidMethodInputError(
            "Le paramètre 'predictors' doit contenir au moins une variable."
        )
    predictor_list = [
        _ensure_non_empty_name(p, "predictors") for p in predictors
    ]
    canonical_family = _normalize_family(family)

    clean, findings, preprocessing, execution_log = _prepare_survey_data(
        df, design, [outcome, *predictor_list], None
    )
    clean = _validate_outcome_for_family(clean, outcome, canonical_family)
    if len(clean) < SURVEY_GLM_SPEC.min_sample_size:
        raise InvalidMethodInputError(
            f"Observations insuffisantes : {len(clean)} < "
            f"{SURVEY_GLM_SPEC.min_sample_size}."
        )

    params = {
        "outcome": outcome,
        "predictors": predictor_list,
        "family": canonical_family,
        "design": _design_to_dict(design),
    }
    raw = call_r_script_with_data("survey_glm.R", clean, params)
    if raw.get("error"):
        raise StatisticalIDEError(f"Erreur R (survey_glm) : {raw['error']}")

    estimates, std_errors, p_values, ci = _coefs_from_r(raw)
    converged = bool(raw.get("converged", False))
    warnings = [str(w) for w in (raw.get("warnings") or [])]

    diagnostics: list[DiagnosticFinding] = list(findings)
    if not converged:
        diagnostics.append(
            DiagnosticFinding(
                code="NONCONVERGENCE",
                severity=Severity.CERTAIN_ISSUE,
                message=(
                    "L'ajustement du modèle svyglm n'a pas convergé. "
                    "Les estimations sont peu fiables ; vérifiez la "
                    "spécification et la séparation éventuelle."
                ),
                details={"converged": False, "warnings": warnings},
            )
        )

    n_obs = int(raw.get("n_obs", len(clean)))
    variables = _design_variables(design, None)
    variables[outcome] = {"role": "outcome"}
    for predictor in predictor_list:
        variables[predictor] = {"role": "predictor"}

    code_params = {
        "outcome": outcome,
        "predictors": predictor_list,
        "family": canonical_family,
        "design": _design_to_dict(design),
        "design_domain": design.domain,
    }
    generated_code = _generate_survey_glm_code(code_params)

    execution_log.append(
        f"svyglm (famille {canonical_family}) ajusté sur {n_obs} observations."
    )

    return AnalysisResult(
        method=SURVEY_GLM_SPEC.method_id,
        dataset_id="",
        variables=variables,
        sample_size=n_obs,
        preprocessing=preprocessing,
        estimates=estimates,
        standard_errors=std_errors,
        confidence_intervals=ci,
        p_values=p_values,
        model_metrics={
            "method_family": SURVEY_GLM_SPEC.family,
            "model": "survey_glm",
            "n_obs_used": n_obs,
            "family": raw.get("family", canonical_family),
            "link": raw.get("link"),
            "deviance": _finite_or_none(raw.get("deviance")),
            "null_deviance": _finite_or_none(raw.get("null_deviance")),
            "df_residual": _finite_or_none(raw.get("df_residual")),
            "df_null": _finite_or_none(raw.get("df_null")),
            "dispersion": _finite_or_none(raw.get("dispersion")),
            "aic": _finite_or_none(raw.get("aic")),
            "converged": converged,
            "design": _design_to_dict(design),
        },
        diagnostics=diagnostics,
        warnings=warnings,
        assumptions_checked=list(SURVEY_GLM_SPEC.assumptions),
        generated_code=generated_code,
        execution_log=execution_log,
        software_versions={
            "r": raw.get("r_version"),
            "survey": raw.get("survey_version"),
            "pandas": pd.__version__,
        },
    )


def _generate_survey_glm_code(params: dict[str, Any]) -> str:
    design = params.get("design", {})
    design_expr = (
        "SurveyDesign("
        f"weight={design.get('weight')!r}, "
        f"strata={design.get('strata')!r}, "
        f"cluster={design.get('cluster')!r}, "
        f"fpc={design.get('fpc')!r}, "
        f"nest={bool(design.get('nest', False))!r}, "
        f"domain={params.get('design_domain')!r})"
    )
    return f'''# Modèle linéaire généralisé pondéré pour enquête (R : survey::svyglm)
import pandas as pd
from app.survey.design import SurveyDesign
from app.survey.models import run_survey_glm

df = pd.read_csv("donnees.csv")
design = {design_expr}
result = run_survey_glm(
    df, design,
    outcome={params.get("outcome")!r},
    predictors={params.get("predictors")!r},
    family={params.get("family")!r},
)
print(result.estimates)
'''


register_method(SURVEY_GLM_SPEC, run_survey_glm)
register_codegen(SURVEY_GLM_SPEC.method_id, _generate_survey_glm_code)
