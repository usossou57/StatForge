"""Risques Concurrents (Competing Risks) - Phase 21 T21.4."""
from __future__ import annotations

from typing import Any

import pandas as pd

from app.errors import DependencyMissingError, InvalidMethodInputError
from app.results.codegen import register_codegen
from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, register_method
from app.survival.validation import validate_survival_inputs

COMPETING_SPEC = MethodSpec(
    method_id="competing_risks",
    label_fr="Risques Concurrents (Incidence Cumulative)",
    family="survival",
    engine="python",
    outcome_types=["duration"],
    predictor_types=["categorical"],
    min_sample_size=20,
    assumptions=[
        "Risques concurrents mutuellement exclusifs",
        "Censure indépendante",
        "Indépendance des observations",
    ],
    reference_impl="lifelines.AalenJohansenFitter",
    r_reference="cmprsk::cuminc",
    phase=21,
    extra="survival",
    default_params={},
)


def _generate_cr_code(params: dict[str, Any]) -> str:
    duration = params.get("duration", "time")
    event_type = params.get("event_type", "event_type")
    event_of_interest = params.get("event_of_interest", 1)
    group = params.get("group")
    
    if group:
        group_code = f"""
# Estimation par groupe
groups = df["{group}"].unique()
for g in groups:
    df_g = df[df["{group}"] == g]
    ajf.fit(df_g["{duration}"], df_g["{event_type}"], event_of_interest={event_of_interest})
    print(f"Groupe {{g}}:")
    print(ajf.cumulative_density_)
"""
    else:
        group_code = f"""
ajf.fit(df["{duration}"], df["{event_type}"], event_of_interest={event_of_interest})
print(ajf.cumulative_density_)
"""

    return f'''import pandas as pd
from lifelines import AalenJohansenFitter

# 1. Chargement
df = pd.read_csv("donnees.csv")

# 2. Aalen-Johansen
ajf = AalenJohansenFitter()
{group_code}
'''


def run_cumulative_incidence(
    df: pd.DataFrame,
    duration: str,
    event_type: str,
    event_of_interest: int | str,
    group: str | None = None,
) -> AnalysisResult:
    try:
        from lifelines import AalenJohansenFitter
    except ImportError as exc:
        raise DependencyMissingError(
            "L'extra 'survival' est requis pour les risques concurrents. "
            "Installez-le avec : uv add --optional survival lifelines"
        ) from exc

    execution_log: list[str] = []
    warnings: list[str] = []

    validate_survival_inputs(
        df,
        duration,
        event_type,
        binary_event=False,
        extra_columns=[group] if group else None,
    )

    if event_of_interest not in df[event_type].unique():
        raise InvalidMethodInputError(
            f"event_of_interest '{event_of_interest}' absent de {event_type}"
        )

    clean_df = df[[duration, event_type] + ([group] if group else [])].dropna()
    n_before = len(df)
    n_after = len(clean_df)

    if n_after < COMPETING_SPEC.min_sample_size:
        raise InvalidMethodInputError(
            f"Observations insuffisantes : {n_after} < {COMPETING_SPEC.min_sample_size}"
        )

    preprocessing: list[str] = []
    if n_before != n_after:
        preprocessing.append(f"Suppression de {n_before - n_after} lignes avec NA.")
        execution_log.append(preprocessing[0])

    if clean_df[event_type].nunique() < 2:
        warnings.append(
            "Un seul type d'événement observé : aucun risque concurrent identifiable."
        )

    ajf = AalenJohansenFitter()
    ci_records = []

    if group:
        n_groups = clean_df[group].nunique()
        if n_groups > 10:
            warnings.append("Beaucoup de groupes pour l'affichage.")
        
        for g in clean_df[group].unique():
            df_g = clean_df[clean_df[group] == g]
            ajf.fit(
                df_g[duration],
                df_g[event_type],
                event_of_interest=event_of_interest,
            )
            ci = ajf.cumulative_density_.reset_index()
            ci[group] = g
            ci_records.append(ci)
        
        execution_log.append(f"Stratifié par {group} ({n_groups} groupes)")
        ci_df = pd.concat(ci_records, ignore_index=True)
        ci_df.columns = ["time", "cumulative_incidence", group]
    else:
        ajf.fit(
            clean_df[duration],
            clean_df[event_type],
            event_of_interest=event_of_interest,
        )
        execution_log.append("Estimation globale")
        ci = ajf.cumulative_density_.reset_index()
        ci_df = ci.rename(columns={ci.columns[1]: "cumulative_incidence"})
        ci_df.columns = ["time", "cumulative_incidence"]

    model_metrics = {
        "method_family": COMPETING_SPEC.family,
        "n_obs_used": len(clean_df),
        "n_obs_dropped": len(df) - len(clean_df),
        "event_of_interest": event_of_interest,
        "n_event_types": clean_df[event_type].nunique(),
        "tables": {
            "cumulative_incidence": ci_df.to_dict(orient="records"),
        },
    }
    if group:
        model_metrics["n_groups"] = clean_df[group].nunique()

    code_params = {
        "duration": duration,
        "event_type": event_type,
        "event_of_interest": event_of_interest,
        "group": group,
    }
    generated_code = _generate_cr_code(code_params)

    return AnalysisResult(
        method=COMPETING_SPEC.method_id,
        dataset_id="",
        variables={
            duration: {"role": "duration"},
            event_type: {"role": "event_type"},
            **({group: {"role": "group"}} if group else {}),
        },
        sample_size=len(clean_df),
        preprocessing=preprocessing,
        estimates={},
        standard_errors={},
        confidence_intervals={},
        p_values={},
        model_metrics=model_metrics,
        diagnostics=[],
        warnings=warnings,
        assumptions_checked=COMPETING_SPEC.assumptions,
        generated_code=generated_code,
        execution_log=execution_log,
        software_versions={"lifelines": "installed"},
    )


register_method(COMPETING_SPEC, run_cumulative_incidence)

# Alias ID aligné nom d'outil (dette registre)
try:
    from dataclasses import replace as _dc_replace
    register_method(_dc_replace(COMPETING_SPEC, method_id="cumulative_incidence"), run_cumulative_incidence)
except Exception:  # noqa: BLE001, S110
    pass
register_codegen(COMPETING_SPEC.method_id, _generate_cr_code)