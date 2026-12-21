"""Médiation causale et analyse de sensibilité E-value (Phase 24 T24.7).

Hypothèses d'identification (à afficher, jamais à valider automatiquement) :
pas de confusion non mesurée exposition-résultat, médiateur-résultat,
exposition-médiateur, et pas d'effet du traitement sur un confondeur
médiateur-résultat. Résultat non causal sans ces hypothèses.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from app.errors import InvalidMethodInputError
from app.results.codegen import register_codegen
from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, register_method

CAUSAL_WARNINGS = [
    "Hypothèse d'identification : absence de confusion non mesurée exposition-résultat.",
    "Hypothèse d'identification : absence de confusion non mesurée médiateur-résultat.",
    "Hypothèse d'identification : absence de confusion non mesurée exposition-médiateur.",
    "Hypothèse d'identification : aucun confondeur médiateur-résultat n'est affecté par le traitement.",
    "Hypothèse d'identification : SUTVA/consistance.",
    "Résultat associatif sous ces hypothèses ; ne constitue pas une preuve causale.",
]

MEDIATION_SPEC = MethodSpec(
    method_id="mediation",
    label_fr="Analyse de médiation",
    family="causal",
    engine="python",
    outcome_types=["continuous", "binary"],
    predictor_types=["continuous", "binary", "categorical"],
    min_sample_size=30,
    assumptions=list(CAUSAL_WARNINGS),
    reference_impl="statsmodels.stats.mediation.Mediation",
    r_reference="mediation::mediate",
    phase=24,
    extra=None,
    default_params={},
)

EVALUE_REFERENCE = (
    "VanderWeele, T.J. & Ding, P. (2017). Sensitivity Analysis in Observational "
    "Research: Introducing the E-Value. Annals of Internal Medicine, 167(4), 268-274."
)


def compute_e_value(estimate: float, ci_bound: float | None = None, kind: str = "RR") -> dict[str, Any]:
    """Calcule la E-value (VanderWeele & Ding, 2017).

    Args:
        estimate: Estimation ponctuelle (RR/OR/HR > 0, ou MD standardisé).
        ci_bound: Borne de l'IC la plus proche de la valeur nulle (optionnelle).
        kind: Type d'estimation : ``RR``, ``OR`` (approximation rare outcome),
            ``HR`` (approximation rare outcome), ``MD`` (différence de moyenne
            standardisée, convertie en RR approximatif).

    Returns:
        Dictionnaire avec E-value ponctuelle et E-value pour la borne IC.
    """
    kind_norm = kind.strip().upper()
    if kind_norm not in {"RR", "OR", "HR", "MD"}:
        raise InvalidMethodInputError(
            f"Type d'estimation non supporté pour E-value : '{kind}'. "
            "Choisir : RR, OR, HR ou MD."
        )
    if not isinstance(estimate, (int, float)) or not np.isfinite(float(estimate)):
        raise InvalidMethodInputError("Le paramètre 'estimate' doit être numérique fini.")

    est = float(estimate)

    def _to_rr(value: float) -> float:
        if kind_norm == "RR":
            rr = value
        elif kind_norm in {"OR", "HR"}:
            # Approximation VanderWeele & Ding (2017) : conversion conservative via sqrt(OR/HR).
            if value <= 0:
                raise InvalidMethodInputError("OR/HR doit être > 0 pour le calcul de la E-value.")
            rr = math.sqrt(value)
        else:  # MD (standardized)
            rr = math.exp(0.91 * value)
        if rr <= 0:
            raise InvalidMethodInputError("L'estimation convertie en RR doit être > 0.")
        return rr

    def _evalue_rr(rr: float) -> float:
        rr_use = rr if rr >= 1 else 1.0 / rr
        return rr_use + math.sqrt(rr_use * (rr_use - 1.0))

    rr_est = _to_rr(est)
    e_point = _evalue_rr(rr_est)

    e_ci = None
    if ci_bound is not None:
        if not isinstance(ci_bound, (int, float)) or not np.isfinite(float(ci_bound)):
            raise InvalidMethodInputError("Le paramètre 'ci_bound' doit être numérique fini.")
        ci_val = float(ci_bound)
        rr_ci = _to_rr(ci_val)
        # If CI already crosses null, E-value for CI is 1
        null_rr = 1.0
        if (rr_est >= 1 and rr_ci <= null_rr) or (rr_est <= 1 and rr_ci >= null_rr):
            e_ci = 1.0
        else:
            e_ci = _evalue_rr(rr_ci)

    return {
        "estimate": est,
        "kind": kind_norm,
        "rr_equivalent": rr_est,
        "e_value_point": e_point,
        "e_value_ci": e_ci,
        "ci_bound": float(ci_bound) if ci_bound is not None else None,
        "reference": EVALUE_REFERENCE,
        "interpretation": (
            "La E-value est l'association minimale (RR) qu'un facteur de confusion "
            "non mesuré devrait avoir avec le traitement et le résultat, "
            "conditionnellement aux covariables mesurées, pour expliquer totalement "
            "l'effet observé."
        ),
    }


def run_mediation(
    df: pd.DataFrame,
    outcome: str,
    treatment: str,
    mediator: str,
    covariates: list[str] | None = None,
) -> AnalysisResult:
    """Analyse de médiation via statsmodels.stats.mediation.Mediation."""
    import statsmodels.api as sm
    from statsmodels.stats.mediation import Mediation

    if not isinstance(df, pd.DataFrame):
        raise InvalidMethodInputError("Le paramètre 'df' doit être un pandas DataFrame.")
    for col, role in [(outcome, "outcome"), (treatment, "treatment"), (mediator, "mediator")]:
        if not isinstance(col, str) or not col or col not in df.columns:
            raise InvalidMethodInputError(f"Colonne {role} '{col}' absente des données.")
    covariates = list(covariates or [])
    for cov in covariates:
        if cov not in df.columns:
            raise InvalidMethodInputError(f"Colonne covariate '{cov}' absente des données.")

    cols = [outcome, treatment, mediator, *covariates]
    clean = df[cols].dropna().copy()
    if len(clean) < 30:
        raise InvalidMethodInputError("Pas assez d'observations complètes (minimum 30).")

    for col in [outcome, mediator]:
        clean[col] = pd.to_numeric(clean[col], errors="coerce")
    if clean[[outcome, mediator]].isna().any().any():
        raise InvalidMethodInputError("outcome et mediator doivent être numériques.")

    # treatment can be binary/categorical
    if pd.api.types.is_numeric_dtype(clean[treatment]):
        clean[treatment] = clean[treatment].astype(float)
    else:
        unique = sorted(clean[treatment].dropna().unique().tolist(), key=lambda x: str(x))
        if len(unique) != 2:
            raise InvalidMethodInputError("La variable treatment doit être binaire.")
        clean[treatment] = clean[treatment].map({unique[0]: 0.0, unique[1]: 1.0}).astype(float)

    cov_terms = " + ".join(covariates) if covariates else ""
    mediator_formula = f"{mediator} ~ {treatment}" + (f" + {cov_terms}" if cov_terms else "")
    outcome_formula = f"{outcome} ~ {treatment} + {mediator}" + (f" + {cov_terms}" if cov_terms else "")

    mediator_model = sm.OLS.from_formula(mediator_formula, data=clean)
    outcome_model = sm.OLS.from_formula(outcome_formula, data=clean)
    med = Mediation(outcome_model, mediator_model, exposure=treatment, mediator=mediator)
    try:
        med_result = med.fit(method="parametric", n_rep=1000)
    except Exception as exc:
        raise InvalidMethodInputError(f"Échec de l'analyse de médiation : {exc}") from exc

    # med_result.summary() gives a DataFrame; extract values
    summary = med_result.summary()
    # summary index usually includes ACME, ADE, Total effect, Prop. mediated
    estimates: dict[str, float] = {}
    cis: dict[str, tuple[float, float]] = {}
    p_values: dict[str, float] = {}

    def _pick(name_options: list[str]) -> str | None:
        for name in name_options:
            if name in summary.index:
                return name
        return None

    mapping = {
        "acme": ["ACME (average)", "ACME", "ACME (control)", "ACME (treated)"],
        "ade": ["ADE (average)", "ADE", "ADE (control)", "ADE (treated)"],
        "total_effect": ["Total effect", "Total Effect"],
        "proportion_mediated": ["Prop. mediated (average)", "Prop. mediated", "Prop. mediated (control)", "Prop. mediated (treated)"],
    }
    for key, options in mapping.items():
        row_name = _pick(options)
        if row_name is not None:
            row = summary.loc[row_name]
            estimates[key] = float(row.iloc[0])
            # columns typically: Estimate, Lower CI bound, Upper CI bound, P-value
            if len(row) >= 4:
                cis[key] = (float(row.iloc[1]), float(row.iloc[2]))
                p_values[key] = float(row.iloc[3])

    return AnalysisResult(
        method=MEDIATION_SPEC.method_id,
        dataset_id="",
        variables={outcome: {"role": "outcome"}, treatment: {"role": "treatment"}, mediator: {"role": "mediator"}, **{c: {"role": "covariate"} for c in covariates}},
        sample_size=len(clean),
        preprocessing=[],
        estimates=estimates,
        standard_errors={},
        confidence_intervals=cis,
        p_values=p_values,
        model_metrics={"method_family": MEDIATION_SPEC.family, "n_obs": len(clean), "tables": {"mediation_summary": summary.reset_index().to_dict(orient="records")}},
        diagnostics=[],
        warnings=list(CAUSAL_WARNINGS),
        assumptions_checked=list(MEDIATION_SPEC.assumptions),
        generated_code=_generate_mediation_code({"outcome": outcome, "treatment": treatment, "mediator": mediator, "covariates": covariates}),
        execution_log=["Médiation estimée via statsmodels.stats.mediation.Mediation (parametric)."],
        software_versions={"statsmodels": "installed", "pandas": pd.__version__},
    )


def _generate_mediation_code(params: dict[str, Any]) -> str:
    return f'''# Médiation causale (Phase 24)
import pandas as pd
from app.causal.mediation import run_mediation

df = pd.read_csv("donnees.csv")
result = run_mediation(df, outcome={params.get("outcome")!r}, treatment={params.get("treatment")!r}, mediator={params.get("mediator")!r}, covariates={params.get("covariates")!r})
print(result.estimates)
'''


register_method(MEDIATION_SPEC, run_mediation)
register_codegen(MEDIATION_SPEC.method_id, _generate_mediation_code)
