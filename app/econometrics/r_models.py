"""Modèles économétriques via pont R (Phase 22 T22.10).

Méthodes exécutées en R via ``app.r_bridge.bridge.call_r_script``.
Ces méthodes sont marquées ``engine="r"`` dans le registre.
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from app.errors import InvalidMethodInputError, StatisticalIDEError
from app.r_bridge.bridge import call_r_script
from app.results.codegen import register_codegen
from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, register_method

TOBIT_SPEC = MethodSpec(
    method_id="tobit",
    label_fr="Modèle Tobit (censuré)",
    family="econometrics",
    engine="r",
    outcome_types=["continuous"],
    predictor_types=["continuous", "binary"],
    min_sample_size=10,
    assumptions=["Censure connue (gauche/droite)", "Normalité des erreurs (modèle Tobit standard)"],
    reference_impl="AER::tobit",
    r_reference="AER::tobit",
    phase=22,
    extra="econometrics",
    default_params={"left": 0.0, "right": None},
)

HECKMAN_SPEC = MethodSpec(
    method_id="heckman",
    label_fr="Modèle de sélection de Heckman",
    family="econometrics",
    engine="r",
    outcome_types=["continuous"],
    predictor_types=["continuous", "binary"],
    min_sample_size=20,
    assumptions=["Équation de sélection correctement spécifiée", "Identification (variable d'exclusion recommandée)"],
    reference_impl="sampleSelection::heckit",
    r_reference="sampleSelection::heckit",
    phase=22,
    extra="econometrics",
    default_params={"method": "2step"},
)

DYNAMIC_PANEL_GMM_SPEC = MethodSpec(
    method_id="dynamic_panel_gmm",
    label_fr="Panel dynamique GMM (Arellano-Bond)",
    family="econometrics",
    engine="r",
    outcome_types=["continuous"],
    predictor_types=["continuous", "binary"],
    min_sample_size=20,
    assumptions=["Données de panel", "Instruments internes valides (tests Sargan/AR)"],
    reference_impl="plm::pgmm",
    r_reference="plm::pgmm",
    phase=22,
    extra="econometrics",
    default_params={"lags": 1, "transformation": "d", "model": "twosteps", "effect": "individual"},
)


def _ensure_df(df: pd.DataFrame) -> None:
    if not isinstance(df, pd.DataFrame):
        raise InvalidMethodInputError("Le paramètre 'df' doit être un pandas DataFrame.")


def _ensure_cols(df: pd.DataFrame, cols: list[str]) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise InvalidMethodInputError(f"Variables manquantes : {missing}.")


def _records_safe(df: pd.DataFrame) -> list[dict[str, Any]]:
    # json.dumps émet NaN (JSON invalide) pour les flottants manquants ; convertir en None.
    clean = df.astype(object).where(pd.notnull(df), None)
    records: list[dict[str, Any]] = clean.to_dict(orient="records")  # type: ignore[assignment]
    return records


def _finite_or_none(v: Any) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _coefs_from_r(raw: dict[str, Any]) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, tuple[float, float]]]:
    estimates = {str(k): float(v) for k, v in (raw.get("coefficients") or {}).items() if _finite_or_none(v) is not None}
    std_errors = {str(k): float(v) for k, v in (raw.get("standard_errors") or {}).items() if _finite_or_none(v) is not None}
    p_values = {str(k): float(v) for k, v in (raw.get("p_values") or {}).items() if _finite_or_none(v) is not None}
    ci: dict[str, tuple[float, float]] = {}
    for k, v in (raw.get("confidence_intervals") or {}).items():
        if isinstance(v, (list, tuple)) and len(v) == 2:
            lo, hi = _finite_or_none(v[0]), _finite_or_none(v[1])
            if lo is not None and hi is not None:
                ci[str(k)] = (lo, hi)
    return estimates, std_errors, p_values, ci


def _check_r_error(raw: dict[str, Any], method: str) -> None:
    if raw.get("error"):
        raise StatisticalIDEError(f"Erreur R ({method}) : {raw['error']}")


def run_tobit(
    df: pd.DataFrame,
    outcome: str,
    predictors: list[str],
    *,
    left: float = 0.0,
    right: float | None = None,
) -> AnalysisResult:
    """Modèle Tobit via AER::tobit (R)."""
    _ensure_df(df)
    if not isinstance(outcome, str) or not outcome:
        raise InvalidMethodInputError("Le paramètre 'outcome' doit être une chaîne non vide.")
    if not isinstance(predictors, list) or not predictors:
        raise InvalidMethodInputError("Le paramètre 'predictors' doit contenir au moins une variable.")
    _ensure_cols(df, [outcome, *predictors])
    work = df[[outcome, *predictors]].dropna()
    if len(work) < 10:
        raise InvalidMethodInputError("Pas assez d'observations valides (minimum 10).")

    payload = {
        "data": _records_safe(work),
        "outcome": outcome,
        "predictors": predictors,
        "left": left,
        "right": right if right is not None else "Inf",
    }
    raw = call_r_script("tobit.R", payload)
    _check_r_error(raw, "tobit")
    estimates, std_errors, p_values, ci = _coefs_from_r(raw)

    return AnalysisResult(
        method=TOBIT_SPEC.method_id,
        dataset_id="",
        variables={outcome: {"role": "outcome"}, **{p: {"role": "predictor"} for p in predictors}},
        sample_size=int(raw.get("n_obs", len(work))),
        preprocessing=[],
        estimates=estimates,
        standard_errors=std_errors,
        confidence_intervals=ci,
        p_values=p_values,
        model_metrics={
            "method_family": TOBIT_SPEC.family,
            "model": "tobit",
            "n_obs_used": int(raw.get("n_obs", len(work))),
            "log_likelihood": _finite_or_none(raw.get("log_likelihood")),
            "scale": _finite_or_none(raw.get("scale")),
            "left_censoring": left,
            "right_censoring": right,
        },
        diagnostics=[],
        warnings=list(raw.get("warnings") or []),
        assumptions_checked=list(TOBIT_SPEC.assumptions),
        generated_code=_generate_tobit_code({"outcome": outcome, "predictors": predictors, "left": left, "right": right}),
        execution_log=[f"Tobit (AER::tobit) ajusté sur {int(raw.get('n_obs', len(work)))} observations."],
        software_versions={"r_bridge": "subprocess/Rscript", "pandas": pd.__version__},
    )


def run_heckman(
    df: pd.DataFrame,
    selection_outcome: str,
    selection_predictors: list[str],
    outcome: str,
    outcome_predictors: list[str],
    *,
    method: str = "2step",
) -> AnalysisResult:
    """Modèle de sélection de Heckman via sampleSelection::heckit (R)."""
    _ensure_df(df)
    for name, val in [("selection_outcome", selection_outcome), ("outcome", outcome)]:
        if not isinstance(val, str) or not val:
            raise InvalidMethodInputError(f"Le paramètre '{name}' doit être une chaîne non vide.")
    if not isinstance(selection_predictors, list) or not selection_predictors:
        raise InvalidMethodInputError("Le paramètre 'selection_predictors' doit contenir au moins une variable.")
    if not isinstance(outcome_predictors, list) or not outcome_predictors:
        raise InvalidMethodInputError("Le paramètre 'outcome_predictors' doit contenir au moins une variable.")
    cols = list(dict.fromkeys([selection_outcome, outcome, *selection_predictors, *outcome_predictors]))
    _ensure_cols(df, cols)
    # Keep rows where selection vars are present; outcome may be NA when not selected.
    required = list(dict.fromkeys([selection_outcome, *selection_predictors, *outcome_predictors]))
    work = df[cols].dropna(subset=required)
    if len(work) < 20:
        raise InvalidMethodInputError("Pas assez d'observations valides (minimum 20).")

    payload = {
        "data": _records_safe(work),
        "selection_outcome": selection_outcome,
        "selection_predictors": selection_predictors,
        "outcome": outcome,
        "outcome_predictors": outcome_predictors,
        "method": method,
    }
    raw = call_r_script("heckman.R", payload)
    _check_r_error(raw, "heckman")
    estimates, std_errors, p_values, ci = _coefs_from_r(raw)

    return AnalysisResult(
        method=HECKMAN_SPEC.method_id,
        dataset_id="",
        variables={
            outcome: {"role": "outcome"},
            selection_outcome: {"role": "selection_outcome"},
            **{p: {"role": "selection_predictor"} for p in selection_predictors},
            **{p: {"role": "outcome_predictor"} for p in outcome_predictors},
        },
        sample_size=int(raw.get("n_obs", len(work))),
        preprocessing=[],
        estimates=estimates,
        standard_errors=std_errors,
        confidence_intervals=ci,
        p_values=p_values,
        model_metrics={
            "method_family": HECKMAN_SPEC.family,
            "model": "heckman",
            "n_obs_used": int(raw.get("n_obs", len(work))),
            "sigma": _finite_or_none(raw.get("sigma")),
            "rho": _finite_or_none(raw.get("rho")),
            "lambda": _finite_or_none(raw.get("lambda")),
            "selection_coefficients": raw.get("selection_coefficients", {}),
            "estimation_method": str(raw.get("method", method)),
        },
        diagnostics=[],
        warnings=list(raw.get("warnings") or []),
        assumptions_checked=list(HECKMAN_SPEC.assumptions),
        generated_code=_generate_heckman_code({
            "selection_outcome": selection_outcome,
            "selection_predictors": selection_predictors,
            "outcome": outcome,
            "outcome_predictors": outcome_predictors,
            "method": method,
        }),
        execution_log=[f"Heckman (sampleSelection::heckit, method={method}) ajusté sur {int(raw.get('n_obs', len(work)))} observations."],
        software_versions={"r_bridge": "subprocess/Rscript", "pandas": pd.__version__},
    )


def run_dynamic_panel_gmm(
    df: pd.DataFrame,
    entity: str,
    time: str,
    outcome: str,
    predictors: list[str],
    *,
    lags: int = 1,
    transformation: str = "d",
    model: str = "twosteps",
    effect: str = "individual",
) -> AnalysisResult:
    """Panel dynamique GMM (Arellano-Bond) via plm::pgmm (R)."""
    _ensure_df(df)
    for name, val in [("entity", entity), ("time", time), ("outcome", outcome)]:
        if not isinstance(val, str) or not val:
            raise InvalidMethodInputError(f"Le paramètre '{name}' doit être une chaîne non vide.")
    if not isinstance(predictors, list):
        raise InvalidMethodInputError("Le paramètre 'predictors' doit être une liste.")
    cols = list(dict.fromkeys([entity, time, outcome, *predictors]))
    _ensure_cols(df, cols)
    work = df[cols].dropna().sort_values([entity, time])
    if len(work) < 20:
        raise InvalidMethodInputError("Pas assez d'observations valides (minimum 20).")

    payload = {
        "data": _records_safe(work),
        "entity": entity,
        "time": time,
        "outcome": outcome,
        "predictors": predictors,
        "lags": int(lags),
        "transformation": transformation,
        "model": model,
        "effect": effect,
    }
    raw = call_r_script("dynamic_panel_gmm.R", payload)
    _check_r_error(raw, "dynamic_panel_gmm")
    estimates, std_errors, p_values, ci = _coefs_from_r(raw)

    return AnalysisResult(
        method=DYNAMIC_PANEL_GMM_SPEC.method_id,
        dataset_id="",
        variables={entity: {"role": "entity"}, time: {"role": "time"}, outcome: {"role": "outcome"}, **{p: {"role": "predictor"} for p in predictors}},
        sample_size=int(raw.get("n_obs", len(work))),
        preprocessing=[],
        estimates=estimates,
        standard_errors=std_errors,
        confidence_intervals=ci,
        p_values=p_values,
        model_metrics={
            "method_family": DYNAMIC_PANEL_GMM_SPEC.family,
            "model": "dynamic_panel_gmm",
            "n_obs_used": int(raw.get("n_obs", len(work))),
            "sargan_statistic": _finite_or_none(raw.get("sargan_statistic")),
            "sargan_p_value": _finite_or_none(raw.get("sargan_p_value")),
            "ar1_p_value": _finite_or_none(raw.get("ar1_p_value")),
            "ar2_p_value": _finite_or_none(raw.get("ar2_p_value")),
            "lags": int(lags),
            "transformation": transformation,
            "gmm_model": model,
            "effect": effect,
        },
        diagnostics=[],
        warnings=list(raw.get("warnings") or []),
        assumptions_checked=list(DYNAMIC_PANEL_GMM_SPEC.assumptions),
        generated_code=_generate_pgmm_code({
            "entity": entity, "time": time, "outcome": outcome, "predictors": predictors,
            "lags": int(lags), "transformation": transformation, "model": model, "effect": effect,
        }),
        execution_log=[f"Panel GMM dynamique (plm::pgmm) ajusté sur {int(raw.get('n_obs', len(work)))} observations."],
        software_versions={"r_bridge": "subprocess/Rscript", "pandas": pd.__version__},
    )


def _generate_tobit_code(params: dict[str, Any]) -> str:
    outcome = params["outcome"]; predictors = params["predictors"]; left = params["left"]; right = params["right"]
    return f'''# Modèle Tobit via R (AER::tobit)
# Nécessite R + packages AER, jsonlite
import pandas as pd
from app.r_bridge.bridge import call_r_script

df = pd.read_csv("donnees.csv")
payload = {{"data": df[[{outcome!r}] + {predictors!r}].dropna().to_dict(orient="records"),
           "outcome": {outcome!r}, "predictors": {predictors!r}, "left": {left!r}, "right": {right!r}}}
res = call_r_script("tobit.R", payload)
print(res)
'''


def _generate_heckman_code(params: dict[str, Any]) -> str:
    return f'''# Modèle Heckman via R (sampleSelection::heckit)
# Nécessite R + packages sampleSelection, jsonlite
import pandas as pd
from app.r_bridge.bridge import call_r_script

df = pd.read_csv("donnees.csv")
payload = {{"data": df.dropna().to_dict(orient="records"),
           "selection_outcome": {params['selection_outcome']!r},
           "selection_predictors": {params['selection_predictors']!r},
           "outcome": {params['outcome']!r},
           "outcome_predictors": {params['outcome_predictors']!r},
           "method": {params['method']!r}}}
res = call_r_script("heckman.R", payload)
print(res)
'''


def _generate_pgmm_code(params: dict[str, Any]) -> str:
    return f'''# Panel dynamique GMM via R (plm::pgmm)
# Nécessite R + packages plm, jsonlite
import pandas as pd
from app.r_bridge.bridge import call_r_script

df = pd.read_csv("donnees.csv")
payload = {{"data": df.dropna().to_dict(orient="records"),
           "entity": {params['entity']!r}, "time": {params['time']!r},
           "outcome": {params['outcome']!r}, "predictors": {params['predictors']!r},
           "lags": {params['lags']!r}, "transformation": {params['transformation']!r},
           "model": {params['model']!r}, "effect": {params['effect']!r}}}
res = call_r_script("dynamic_panel_gmm.R", payload)
print(res)
'''


register_method(TOBIT_SPEC, run_tobit)
register_codegen(TOBIT_SPEC.method_id, _generate_tobit_code)
register_method(HECKMAN_SPEC, run_heckman)
register_codegen(HECKMAN_SPEC.method_id, _generate_heckman_code)
register_method(DYNAMIC_PANEL_GMM_SPEC, run_dynamic_panel_gmm)
register_codegen(DYNAMIC_PANEL_GMM_SPEC.method_id, _generate_pgmm_code)
