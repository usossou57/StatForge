"""Modèles AFT (Accelerated Failure Time) paramétriques - Phase 21 T21.3."""
from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd

from app.diagnostics.checks_survival import check_survival_censoring
from app.errors import DependencyMissingError, InvalidMethodInputError
from app.results.codegen import register_codegen
from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, register_method
from app.survival.validation import validate_survival_inputs

AFT_SPEC = MethodSpec(
    method_id="aft_regression",
    label_fr="Modèle AFT Paramétrique",
    family="survival",
    engine="python",
    outcome_types=["duration"],
    predictor_types=["continuous", "categorical"],
    min_sample_size=20,
    assumptions=[
        "Distribution paramétrique correcte (Weibull/LogNormal/LogLogistic)",
        "Effets accélérateurs constants",
        "Censure non-informative",
    ],
    reference_impl="lifelines.WeibullAFTFitter / LogNormalAFTFitter / LogLogisticAFTFitter",
    r_reference="survival::survreg",
    phase=21,
    extra="survival",
    default_params={"distribution": "weibull", "penalizer": 0.0},
)


DISTRIBUTIONS = {
    "weibull": ("WeibullAFTFitter", "Weibull"),
    "lognormal": ("LogNormalAFTFitter", "Log-Normal"),
    "loglogistic": ("LogLogisticAFTFitter", "Log-Logistic"),
}

# Paramètres lifelines des modèles AFT : (paramètre de localisation, paramètre auxiliaire).
# Le paramètre de localisation porte les coefficients de régression dont
# l'exponentielle constitue le facteur d'accélération (AF).
AFT_PARAMETERS: dict[str, tuple[str, str]] = {
    "weibull": ("lambda_", "rho_"),
    "lognormal": ("mu_", "sigma_"),
    "loglogistic": ("alpha_", "beta_"),
}


def _aft_param_key(param: str, covariate: str, location_param: str) -> str:
    """Construit une clé unique et lisible pour un paramètre estimé AFT.

    Args:
        param: Nom du paramètre lifelines (ex: 'lambda_', 'rho_').
        covariate: Nom de la covariable (ex: 'x1', 'Intercept').
        location_param: Paramètre de localisation de la distribution.

    Returns:
        Le nom de la covariable pour le paramètre de localisation, sinon le
        nom du paramètre préfixé à celui de la covariable.
    """
    if param == location_param:
        return covariate
    return f"{param}{covariate}"


def _get_lifelines_fitter(distribution: str):
    try:
        import lifelines  # noqa: F401
    except ImportError as exc:
        raise DependencyMissingError(
            "L'extra 'survival' est requis pour les modèles AFT. "
            "Installez-le avec : uv add --optional survival lifelines"
        ) from exc

    from lifelines import (
        LogLogisticAFTFitter,
        LogNormalAFTFitter,
        WeibullAFTFitter,
    )

    mapping = {
        "weibull": WeibullAFTFitter,
        "lognormal": LogNormalAFTFitter,
        "loglogistic": LogLogisticAFTFitter,
    }
    if distribution not in mapping:
        raise InvalidMethodInputError(
            f"Distribution inconnue : {distribution!r}. "
            f"Choix possibles : {list(mapping.keys())}"
        )
    return mapping[distribution]


# Options de convergence resserrées : la vraisemblance AFT est plate pour
# certaines distributions (notamment log-logistique) et les tolérances par
# défaut de SLSQP peuvent laisser des écarts > 1e-4 sur les coefficients.
AFT_FIT_OPTIONS: dict[str, float | int] = {
    "ftol": 1e-12,
    "gtol": 1e-8,
    "maxiter": 2000,
}


def _generate_aft_code(params: dict[str, Any]) -> str:
    duration = params.get("duration", "time")
    event = params.get("event", "event")
    predictors = params.get("predictors", [])
    distribution = params.get("distribution", "weibull")
    penalizer = params.get("penalizer", 0.0)

    class_name, _ = DISTRIBUTIONS[distribution]
    location_param, _ = AFT_PARAMETERS[distribution]
    formula = " + ".join(predictors) if predictors else "1"
    return f'''import pandas as pd
import numpy as np
from lifelines import {class_name}

# 1. Chargement
df = pd.read_csv("donnees.csv")

# 2. AFT {distribution.capitalize()}
aft = {class_name}(penalizer={penalizer})
aft.fit(
    df,
    duration_col="{duration}",
    event_col="{event}",
    formula="{formula}",
    fit_options={AFT_FIT_OPTIONS!r},
)
print(aft.summary)
print("\\nFacteurs d'accélération (exp(coef)) :")
print(aft.summary["exp(coef)"].xs("{location_param}", level="param"))
'''


def run_aft(
    df: pd.DataFrame,
    duration: str,
    event: str,
    predictors: list[str],
    distribution: Literal["weibull", "lognormal", "loglogistic"] = "weibull",
    penalizer: float = 0.0,
) -> AnalysisResult:
    validate_survival_inputs(
        df, duration, event, binary_event=True, extra_columns=list(predictors)
    )

    clean_df = df[[duration, event] + list(predictors)].dropna()
    n_before = len(df)
    n_after = len(clean_df)
    if n_after < AFT_SPEC.min_sample_size:
        raise InvalidMethodInputError(
            f"Observations insuffisantes après nettoyage : {n_after} "
            f"(minimum requis : {AFT_SPEC.min_sample_size})"
        )

    preprocessing: list[str] = []
    if n_before != n_after:
        preprocessing.append(f"Suppression de {n_before - n_after} lignes avec valeurs manquantes.")

    model_class = _get_lifelines_fitter(distribution)
    _, dist_name = DISTRIBUTIONS[distribution]
    location_param, _ = AFT_PARAMETERS[distribution]

    aft = model_class(penalizer=penalizer)
    formula = " + ".join(predictors) if predictors else "1"
    aft.fit(
        clean_df,
        duration_col=duration,
        event_col=event,
        formula=formula,
        fit_options=AFT_FIT_OPTIONS,
    )

    coef = aft.params_
    summary = aft.summary

    estimates: dict[str, float] = {}
    standard_errors: dict[str, float] = {}
    confidence_intervals: dict[str, tuple[float, float]] = {}
    p_values: dict[str, float] = {}

    acceleration_rows: list[dict[str, Any]] = []
    ancillary_rows: list[dict[str, Any]] = []

    is_multi_index = isinstance(coef.index, pd.MultiIndex)
    for idx in coef.index:
        if is_multi_index:
            param_value, covariate_value = idx
            param = str(param_value)
            covariate = str(covariate_value)
        else:
            param = location_param
            covariate = str(idx)

        key = _aft_param_key(param, covariate, location_param)
        coef_value = float(coef.loc[idx])
        se_value = float(aft.standard_errors_.loc[idx])
        p_value = float(summary.loc[idx, "p"])
        af_value = float(np.exp(coef_value))
        ci_lower = float(summary.loc[idx, "exp(coef) lower 95%"])
        ci_upper = float(summary.loc[idx, "exp(coef) upper 95%"])

        estimates[key] = af_value
        standard_errors[key] = se_value
        confidence_intervals[key] = (ci_lower, ci_upper)
        p_values[key] = p_value

        if param == location_param:
            acceleration_rows.append(
                {
                    "variable": covariate,
                    "coef": coef_value,
                    "af": af_value,
                    "se": se_value,
                    "ci_lower": ci_lower,
                    "ci_upper": ci_upper,
                    "p": p_value,
                }
            )
        else:
            ancillary_rows.append(
                {
                    "variable": covariate,
                    "parameter": param,
                    "coef": coef_value,
                    "exp_coef": af_value,
                    "se": se_value,
                    "ci_lower": ci_lower,
                    "ci_upper": ci_upper,
                    "p": p_value,
                }
            )

    n_obs = len(aft.durations)
    n_events = int(aft.event_observed.sum())

    execution_log: list[str] = [
        f"Modèle AFT {dist_name} ajusté",
        (f"AIC: {aft.AIC_:.4f}, BIC: {aft.BIC_:.4f}, " f"Log-likelihood: {aft.log_likelihood_:.4f}"),
    ]

    warnings: list[str] = []
    if penalizer > 0:
        warnings.append(f"Pénalisation L2 appliquée (penalizer={penalizer}). Les coefficients sont shrinkés vers zéro.")

    tables: dict[str, Any] = {"acceleration_factors": acceleration_rows}
    if ancillary_rows:
        tables["ancillary_parameters"] = ancillary_rows

    model_metrics: dict[str, Any] = {
        "method_family": AFT_SPEC.family,
        "distribution": distribution,
        "n_obs_used": n_obs,
        "n_events": n_events,
        "log_likelihood": float(aft.log_likelihood_),
        "aic": float(aft.AIC_),
        "bic": float(aft.BIC_),
        "penalizer": penalizer,
        "tables": tables,
    }

    diagnostics = check_survival_censoring(clean_df, duration, event)

    code_params = {
        "duration": duration,
        "event": event,
        "predictors": list(predictors),
        "distribution": distribution,
        "penalizer": penalizer,
    }
    generated_code = _generate_aft_code(code_params)

    return AnalysisResult(
        method=AFT_SPEC.method_id,
        dataset_id="",
        variables={
            duration: {"role": "duration"},
            event: {"role": "event"},
            **{p: {"role": "predictor"} for p in predictors},
        },
        sample_size=n_obs,
        preprocessing=preprocessing,
        estimates=estimates,
        standard_errors=standard_errors,
        confidence_intervals=confidence_intervals,
        p_values=p_values,
        model_metrics=model_metrics,
        diagnostics=diagnostics,
        warnings=warnings,
        assumptions_checked=list(AFT_SPEC.assumptions),
        generated_code=generated_code,
        execution_log=execution_log,
        software_versions={"lifelines": "installed"},
    )


register_method(AFT_SPEC, run_aft)

# Alias ID aligné nom d'outil (dette registre)
try:
    from dataclasses import replace as _dc_replace
    register_method(_dc_replace(AFT_SPEC, method_id="aft"), run_aft)
except Exception:  # noqa: BLE001, S110
    pass
register_codegen(AFT_SPEC.method_id, _generate_aft_code)