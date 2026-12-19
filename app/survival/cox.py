"""Modèle de Cox (Risques Proportionnels) - Phase 21 T21.2."""
from __future__ import annotations

from typing import Any

import pandas as pd

from app.diagnostics.checks_survival import run_all_survival_diagnostics
from app.errors import DependencyMissingError, InvalidMethodInputError
from app.results.codegen import register_codegen
from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, register_method
from app.survival.validation import validate_survival_inputs

COX_SPEC = MethodSpec(
    method_id="cox_ph",
    label_fr="Modèle de Cox (Risques Proportionnels)",
    family="survival",
    engine="python",
    outcome_types=["duration"],
    predictor_types=["continuous", "categorical"],
    min_sample_size=20,
    assumptions=[
        "Risques proportionnels (PH)",
        "Linéarité des log-hazards",
        "Censure non-informative",
        "Indépendance des observations",
    ],
    reference_impl="lifelines.CoxPHFitter",
    r_reference="survival::coxph",
    phase=21,
    extra="survival",
    default_params={"penalizer": 0.0, "strata": None, "entry": None},
)


def _generate_cox_code(params: dict[str, Any]) -> str:
    duration = params.get("duration", "time")
    event = params.get("event", "event")
    predictors = params.get("predictors", [])
    strata = params.get("strata")
    entry = params.get("entry")
    penalizer = params.get("penalizer", 0.0)

    formula_str = " + ".join(predictors) if predictors else "1"
    strata_arg = f'["{strata}"]' if strata else "None"
    entry_arg = f'"{entry}"' if entry else "None"

    return f'''import pandas as pd
from lifelines import CoxPHFitter

# 1. Chargement
df = pd.read_csv("donnees.csv")

# 2. Modèle de Cox
cph = CoxPHFitter(penalizer={penalizer})
cph.fit(
    df,
    duration_col="{duration}",
    event_col="{event}",
    formula="{formula_str}",
    strata={strata_arg},
    entry_col={entry_arg},
)
print(cph.summary)
print("\\nHazard Ratios (exp(coef)) :")
print(cph.summary[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%"]])
'''


def run_cox_ph(
    df: pd.DataFrame,
    duration: str,
    event: str,
    predictors: list[str],
    strata: str | None = None,
    entry: str | None = None,
    penalizer: float = 0.0,
) -> AnalysisResult:
    """Ajuste un modèle de Cox à risques proportionnels.

    Args:
        df: DataFrame contenant les données.
        duration: Nom de la variable de durée.
        event: Nom de la variable indicatrice d'événement (1/0).
        predictors: Liste des variables explicatives.
        strata: Variable de stratification optionnelle.
        entry: Variable de troncature à gauche optionnelle.
        penalizer: Coefficient de pénalisation ridge (L2).

    Returns:
        AnalysisResult avec hazard ratios, IC et diagnostic PH.
    """
    try:
        from lifelines import CoxPHFitter
        from lifelines.statistics import proportional_hazard_test
    except ImportError as exc:
        raise DependencyMissingError(
            "l'extra 'survival' est requis pour le modèle de Cox. "
            "Installez-le avec : uv add --optional survival lifelines"
        ) from exc

    extra_columns = list(predictors)
    if strata:
        extra_columns.append(strata)
    if entry:
        extra_columns.append(entry)
    validate_survival_inputs(
        df, duration, event, binary_event=True, extra_columns=extra_columns
    )

    execution_log: list[str] = []
    warnings: list[str] = []

    vars_needed = [duration, event] + list(predictors)
    if strata:
        vars_needed.append(strata)
    if entry:
        vars_needed.append(entry)
    clean_df = df[vars_needed].dropna()
    n_before = len(df)
    n_after = len(clean_df)

    if n_after < COX_SPEC.min_sample_size:
        raise InvalidMethodInputError(
            f"Observations insuffisantes : {n_after} < {COX_SPEC.min_sample_size}"
        )

    preprocessing: list[str] = []
    if n_before != n_after:
        preprocessing.append(f"Suppression de {n_before - n_after} lignes avec NA.")
        execution_log.append(preprocessing[0])

    cph = CoxPHFitter(penalizer=penalizer)
    formula = " + ".join(predictors) if predictors else "1"

    cph.fit(
        clean_df,
        duration_col=duration,
        event_col=event,
        formula=formula,
        strata=[strata] if strata else None,
        entry_col=entry if entry else None,
        show_progress=False,
    )

    summary = cph.summary
    estimates: dict[str, float] = {}
    standard_errors: dict[str, float] = {}
    confidence_intervals: dict[str, tuple[float, float]] = {}
    p_values: dict[str, float] = {}
    table_rows: list[dict[str, Any]] = []

    for idx in summary.index:
        if isinstance(idx, tuple):
            key = str(idx[-1])
        else:
            key = str(idx)
        row = summary.loc[idx]
        coef_value = float(row["coef"])
        hr_value = float(row["exp(coef)"])
        se_value = float(row["se(coef)"])
        ci_lower = float(row["exp(coef) lower 95%"])
        ci_upper = float(row["exp(coef) upper 95%"])
        p_value = float(row["p"])

        estimates[key] = hr_value
        standard_errors[key] = se_value
        confidence_intervals[key] = (ci_lower, ci_upper)
        p_values[key] = p_value
        table_rows.append(
            {
                "variable": key,
                "coef": coef_value,
                "hr": hr_value,
                "se": se_value,
                "ci_lower": ci_lower,
                "ci_upper": ci_upper,
                "p_value": p_value,
            }
        )

    n_obs = len(clean_df)
    n_events = int(clean_df[event].sum())

    model_metrics = {
        "method_family": COX_SPEC.family,
        "n_obs_used": n_obs,
        "n_events": n_events,
        "log_likelihood": float(cph.log_likelihood_),
        "aic": float(cph.AIC_partial_),
        "concordance": float(cph.concordance_index_),
        "penalizer": penalizer,
        "tables": {
            "hazard_ratios": table_rows,
        },
    }

    ph_results = None
    if entry is None:
        ph_results = proportional_hazard_test(cph, clean_df, time_transform="rank")
    else:
        warnings.append(
            "Diagnostic des risques proportionnels (résidus de Schoenfeld) non "
            "calculé : lifelines ne fournit pas les résidus en présence de "
            "troncature à gauche (entry). Vérifiez l'hypothèse PH par ailleurs."
        )
    diagnostics = run_all_survival_diagnostics(
        clean_df,
        duration,
        event,
        group=strata,
        ph_results=ph_results,
    )

    execution_log.append(
        f"Modèle Cox ajusté: {len(predictors)} prédicteurs, {n_events} événements"
    )
    execution_log.append(f"Concordance (C-index): {cph.concordance_index_:.4f}")

    code_params = {
        "duration": duration,
        "event": event,
        "predictors": list(predictors),
        "strata": strata,
        "entry": entry,
        "penalizer": penalizer,
    }
    generated_code = _generate_cox_code(code_params)

    variables: dict[str, dict[str, str]] = {
        duration: {"role": "duration"},
        event: {"role": "event"},
        **{p: {"role": "predictor"} for p in predictors},
    }
    if strata:
        variables[strata] = {"role": "strata"}
    if entry:
        variables[entry] = {"role": "entry"}

    return AnalysisResult(
        method=COX_SPEC.method_id,
        dataset_id="",
        variables=variables,
        sample_size=n_obs,
        preprocessing=preprocessing,
        estimates=estimates,
        standard_errors=standard_errors,
        confidence_intervals=confidence_intervals,
        p_values=p_values,
        model_metrics=model_metrics,
        diagnostics=diagnostics,
        warnings=warnings,
        assumptions_checked=COX_SPEC.assumptions,
        generated_code=generated_code,
        execution_log=execution_log,
        software_versions={"lifelines": "installed"},
    )


register_method(COX_SPEC, run_cox_ph)
register_codegen(COX_SPEC.method_id, _generate_cox_code)
