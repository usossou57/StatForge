"""Différences de différences et event study (Phase 24 T24.5).

Hypothèses d'identification (à afficher, jamais à valider automatiquement) :
tendances parallèles, absence de choc simultané confondant, SUTVA/consistance,
pas d'anticipation (pour event study). Les tests de pré-tendances sont
informatifs mais ne prouvent pas les tendances parallèles.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.errors import InvalidMethodInputError
from app.results.codegen import register_codegen
from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, register_method

CAUSAL_WARNINGS = [
    "Hypothèse d'identification : tendances parallèles entre groupes traité et contrôle.",
    "Hypothèse d'identification : absence de choc confondant simultané au traitement.",
    "Hypothèse d'identification : SUTVA/consistance (pas d'interférence, traitement bien défini).",
    "Résultat associatif sous ces hypothèses ; ne constitue pas une preuve causale.",
]

DID_SPEC = MethodSpec(
    method_id="difference_in_differences",
    label_fr="Différences de différences (DiD)",
    family="causal",
    engine="python",
    outcome_types=["continuous"],
    predictor_types=["binary", "continuous", "categorical"],
    min_sample_size=20,
    assumptions=list(CAUSAL_WARNINGS),
    reference_impl="statsmodels OLS (interaction treated*post)",
    r_reference="fixest::feols / did",
    phase=24,
    extra=None,
    default_params={"covariates": None, "cluster": None},
)

EVENT_STUDY_SPEC = MethodSpec(
    method_id="event_study",
    label_fr="Event study (pré-tendances)",
    family="causal",
    engine="python",
    outcome_types=["continuous"],
    predictor_types=["binary", "continuous", "categorical"],
    min_sample_size=20,
    assumptions=list(CAUSAL_WARNINGS) + [
        "Hypothèse supplémentaire : absence d'anticipation du traitement.",
    ],
    reference_impl="statsmodels OLS (leads/lags)",
    r_reference="fixest::feols",
    phase=24,
    extra=None,
    default_params={},
)


def _check_col(df: pd.DataFrame, col: str, role: str) -> None:
    if not isinstance(col, str) or not col:
        raise InvalidMethodInputError(f"Le paramètre '{role}' doit être une chaîne non vide.")
    if col not in df.columns:
        raise InvalidMethodInputError(f"Colonne {role} '{col}' absente des données.")


def _binary_series(df: pd.DataFrame, col: str) -> pd.Series:
    s = df[col]
    if s.isna().any():
        raise InvalidMethodInputError(f"La colonne '{col}' contient des valeurs manquantes.")
    unique = set(pd.Series(s.unique()).dropna().tolist())
    if unique.issubset({0, 1}):
        return s.astype(int)
    if unique.issubset({False, True}):
        return s.astype(int)
    if len(unique) != 2:
        raise InvalidMethodInputError(f"La colonne '{col}' doit être binaire.")
    ordered = sorted(unique, key=lambda x: str(x))
    return s.map({ordered[0]: 0, ordered[1]: 1}).astype(int)


def run_did(
    df: pd.DataFrame,
    outcome: str,
    treated: str,
    post: str,
    covariates: list[str] | None = None,
    cluster: str | None = None,
) -> AnalysisResult:
    """Estime un effet DiD par OLS avec interaction treated*post."""
    import statsmodels.api as sm

    if not isinstance(df, pd.DataFrame):
        raise InvalidMethodInputError("Le paramètre 'df' doit être un pandas DataFrame.")
    for col, role in [(outcome, "outcome"), (treated, "treated"), (post, "post")]:
        _check_col(df, col, role)
    covariates = list(covariates or [])
    for cov in covariates:
        _check_col(df, cov, "covariate")
    if cluster is not None:
        _check_col(df, cluster, "cluster")

    cols = [outcome, treated, post, *covariates, *([cluster] if cluster else [])]
    clean = df[cols].dropna().copy()
    if len(clean) < 20:
        raise InvalidMethodInputError("Pas assez d'observations complètes (minimum 20).")

    clean[treated] = _binary_series(clean, treated)
    clean[post] = _binary_series(clean, post)
    clean[outcome] = pd.to_numeric(clean[outcome], errors="coerce")
    if clean[outcome].isna().any():
        raise InvalidMethodInputError(f"La colonne outcome '{outcome}' doit être numérique.")
    clean["treated_post"] = clean[treated] * clean[post]

    X_cols = [treated, post, "treated_post", *covariates]
    X = clean[X_cols].copy()
    # encode categorical covariates
    cat_cols = [c for c in covariates if not pd.api.types.is_numeric_dtype(X[c])]
    if cat_cols:
        X = pd.get_dummies(X, columns=cat_cols, drop_first=True, dtype=float)
    X = sm.add_constant(X.astype(float), has_constant="add")
    y = clean[outcome].astype(float)

    model = sm.OLS(y, X)
    if cluster is not None:
        groups = clean[cluster]
        fit = model.fit(cov_type="cluster", cov_kwds={"groups": groups})
    else:
        fit = model.fit(cov_type="HC1")

    params = fit.params.to_dict()
    bse = fit.bse.to_dict()
    pvals = fit.pvalues.to_dict()
    conf = fit.conf_int()

    estimates = {k: float(v) for k, v in params.items()}
    ses = {k: float(v) for k, v in bse.items()}
    p_values = {k: float(v) for k, v in pvals.items()}
    cis = {k: (float(conf.loc[k, 0]), float(conf.loc[k, 1])) for k in conf.index}

    did_effect = estimates.get("treated_post", float("nan"))

    return AnalysisResult(
        method=DID_SPEC.method_id,
        dataset_id="",
        variables={outcome: {"role": "outcome"}, treated: {"role": "treated"}, post: {"role": "post"}, **{c: {"role": "covariate"} for c in covariates}},
        sample_size=len(clean),
        preprocessing=[],
        estimates=estimates,
        standard_errors=ses,
        confidence_intervals=cis,
        p_values=p_values,
        model_metrics={
            "method_family": DID_SPEC.family,
            "did_effect": did_effect,
            "n_obs": len(clean),
            "r2": float(fit.rsquared),
            "cluster": cluster,
            "cov_type": "cluster" if cluster else "HC1",
        },
        diagnostics=[],
        warnings=list(CAUSAL_WARNINGS),
        assumptions_checked=list(DID_SPEC.assumptions),
        generated_code=_generate_did_code({"outcome": outcome, "treated": treated, "post": post, "covariates": covariates, "cluster": cluster}),
        execution_log=["DiD estimé par OLS avec interaction treated*post."],
        software_versions={"statsmodels": "installed", "pandas": pd.__version__},
    )


def run_event_study(
    df: pd.DataFrame,
    outcome: str,
    entity: str,
    time: str,
    treated_group: str,
    event_time: str,
    reference_period: int = -1,
) -> AnalysisResult:
    """Event study avec leads/lags et test de pré-tendances."""
    import statsmodels.api as sm

    if not isinstance(df, pd.DataFrame):
        raise InvalidMethodInputError("Le paramètre 'df' doit être un pandas DataFrame.")
    for col, role in [(outcome, "outcome"), (entity, "entity"), (time, "time"), (treated_group, "treated_group"), (event_time, "event_time")]:
        _check_col(df, col, role)

    clean = df[[outcome, entity, time, treated_group, event_time]].dropna().copy()
    if len(clean) < 20:
        raise InvalidMethodInputError("Pas assez d'observations complètes (minimum 20).")
    clean[treated_group] = _binary_series(clean, treated_group)
    clean[outcome] = pd.to_numeric(clean[outcome], errors="coerce")
    clean[time] = pd.to_numeric(clean[time], errors="coerce")
    clean[event_time] = pd.to_numeric(clean[event_time], errors="coerce")
    if clean[[outcome, time, event_time]].isna().any().any():
        raise InvalidMethodInputError("outcome, time et event_time doivent être numériques.")

    # relative time only for treated group; controls get 0 (never treated)
    clean["rel_time"] = clean[time] - clean[event_time]
    clean.loc[clean[treated_group] == 0, "rel_time"] = 0

    rel_values = sorted({int(v) for v in clean.loc[clean[treated_group] == 1, "rel_time"].dropna().unique()})
    if reference_period not in rel_values:
        # pick closest negative or 0
        candidates = [v for v in rel_values if v < 0]
        reference_period = max(candidates) if candidates else rel_values[0]
    periods = [v for v in rel_values if v != reference_period]

    for k in periods:
        col = f"leadlag_{k}".replace("-", "m")
        clean[col] = ((clean[treated_group] == 1) & (clean["rel_time"] == k)).astype(int)

    leadlag_cols = [f"leadlag_{k}".replace("-", "m") for k in periods]
    # add time fixed effects to absorb common trends
    time_dummies = pd.get_dummies(clean[time].astype(int), prefix="time", drop_first=True, dtype=float)
    X = pd.concat([clean[leadlag_cols].astype(float), time_dummies], axis=1)
    # also control for treated_group level
    X[treated_group] = clean[treated_group].astype(float)
    X = sm.add_constant(X, has_constant="add")
    y = clean[outcome].astype(float)
    fit = sm.OLS(y, X).fit(cov_type="HC1")

    estimates = {k: float(v) for k, v in fit.params.to_dict().items()}
    ses = {k: float(v) for k, v in fit.bse.to_dict().items()}
    p_values = {k: float(v) for k, v in fit.pvalues.to_dict().items()}
    conf = fit.conf_int()
    cis = {k: (float(conf.loc[k, 0]), float(conf.loc[k, 1])) for k in conf.index}

    # pre-trend test: joint F-test on pre-treatment coefficients
    pre_cols = [f"leadlag_{k}".replace("-", "m") for k in periods if k < 0]
    pretrend_pvalue = None
    pretrend_stat = None
    if pre_cols:
        r_matrix = np.zeros((len(pre_cols), len(fit.params)))
        for i, col in enumerate(pre_cols):
            if col in fit.params.index:
                r_matrix[i, list(fit.params.index).index(col)] = 1.0
        f_test = fit.f_test(r_matrix)
        pretrend_stat = float(np.asarray(f_test.fvalue).ravel()[0])
        pretrend_pvalue = float(np.asarray(f_test.pvalue).ravel()[0])

    diagnostics = []
    if pretrend_pvalue is not None and pretrend_pvalue < 0.05:
        from app.diagnostics.models import DiagnosticFinding, Severity
        diagnostics.append(DiagnosticFinding(
            code="PRETREND_VIOLATION",
            severity=Severity.WARNING,
            message="Le test de pré-tendances est significatif (p < 0.05) : les tendances parallèles sont suspectes.",
            details={"p_value": pretrend_pvalue, "f_stat": pretrend_stat, "n_pre_periods": len(pre_cols)},
        ))

    warnings = list(CAUSAL_WARNINGS) + [
        "Hypothèse supplémentaire : absence d'anticipation du traitement.",
        "Les tests de pré-tendances sont informatifs mais ne prouvent pas les tendances parallèles.",
    ]

    return AnalysisResult(
        method=EVENT_STUDY_SPEC.method_id,
        dataset_id="",
        variables={outcome: {"role": "outcome"}, treated_group: {"role": "treated_group"}, time: {"role": "time"}, event_time: {"role": "event_time"}},
        sample_size=len(clean),
        preprocessing=[f"Période de référence omise : {reference_period}."],
        estimates=estimates,
        standard_errors=ses,
        confidence_intervals=cis,
        p_values=p_values,
        model_metrics={
            "method_family": EVENT_STUDY_SPEC.family,
            "reference_period": reference_period,
            "periods": periods,
            "pretrend_test_pvalue": pretrend_pvalue,
            "pretrend_test_stat": pretrend_stat,
            "n_obs": len(clean),
            "r2": float(fit.rsquared),
        },
        diagnostics=diagnostics,
        warnings=warnings,
        assumptions_checked=list(EVENT_STUDY_SPEC.assumptions),
        generated_code=_generate_event_study_code({"outcome": outcome, "entity": entity, "time": time, "treated_group": treated_group, "event_time": event_time, "reference_period": reference_period}),
        execution_log=["Event study estimée par OLS avec leads/lags."],
        software_versions={"statsmodels": "installed", "pandas": pd.__version__},
    )


def _generate_did_code(params: dict[str, Any]) -> str:
    return f'''# Différences de différences (Phase 24)
import pandas as pd
from app.causal.did import run_did

df = pd.read_csv("donnees.csv")
result = run_did(df, outcome={params.get("outcome")!r}, treated={params.get("treated")!r}, post={params.get("post")!r}, covariates={params.get("covariates")!r}, cluster={params.get("cluster")!r})
print(result.estimates)
'''


def _generate_event_study_code(params: dict[str, Any]) -> str:
    return f'''# Event study (Phase 24)
import pandas as pd
from app.causal.did import run_event_study

df = pd.read_csv("donnees.csv")
result = run_event_study(df, outcome={params.get("outcome")!r}, entity={params.get("entity")!r}, time={params.get("time")!r}, treated_group={params.get("treated_group")!r}, event_time={params.get("event_time")!r}, reference_period={params.get("reference_period", -1)!r})
print(result.model_metrics["pretrend_test_pvalue"])
'''


register_method(DID_SPEC, run_did)

# Alias ID aligné nom d'outil (dette registre)
try:
    from dataclasses import replace as _dc_replace
    register_method(_dc_replace(DID_SPEC, method_id="did"), run_did)
except Exception:  # noqa: BLE001, S110
    pass
register_method(EVENT_STUDY_SPEC, run_event_study)
register_codegen(DID_SPEC.method_id, _generate_did_code)
register_codegen(EVENT_STUDY_SPEC.method_id, _generate_event_study_code)
