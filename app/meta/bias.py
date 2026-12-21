"""Biais de publication et méta-régression (Phase 23 T23.7).

Implémente via R (package ``metafor``) :

- ``run_egger_test`` : test d'asymétrie du funnel plot (``metafor::regtest``) ;
- ``run_trim_and_fill`` : méthode trim-and-fill (``metafor::trimfill``) ;
- ``run_meta_regression`` : méta-régression avec modérateurs (``metafor::rma``).

Les tests de biais de publication manquent de puissance avec moins de 10 études ;
un avertissement est émis dans ce cas.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from app.diagnostics.models import DiagnosticFinding, Severity
from app.errors import InvalidMethodInputError, StatisticalIDEError
from app.r_bridge.bridge import call_r_script_with_data
from app.results.codegen import register_codegen
from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, register_method

_FEW_STUDIES_THRESHOLD = 10
_FEW_STUDIES_WARNING = (
    "Les tests de biais de publication manquent de puissance avec moins de 10 études ; "
    "l'interprétation doit être prudente."
)

EGGER_SPEC = MethodSpec(
    method_id="meta_egger_test",
    label_fr="Test d'Egger (biais de publication)",
    family="meta",
    engine="r",
    outcome_types=["continuous"],
    predictor_types=[],
    min_sample_size=3,
    assumptions=[
        "Indépendance des études",
        "Relation linéaire entre effet et erreur standard sous l'hypothèse nulle",
        "Puissance limitée si moins de 10 études",
    ],
    reference_impl="metafor::regtest",
    r_reference="metafor::regtest",
    phase=23,
    extra=None,
    default_params={"method": "REML"},
)

TRIM_FILL_SPEC = MethodSpec(
    method_id="meta_trim_fill",
    label_fr="Trim-and-fill (biais de publication)",
    family="meta",
    engine="r",
    outcome_types=["continuous"],
    predictor_types=[],
    min_sample_size=3,
    assumptions=[
        "Indépendance des études",
        "Asymétrie du funnel plot attribuable à un biais de publication",
        "Méthode sensible au choix du modèle et à l'hétérogénéité",
    ],
    reference_impl="metafor::trimfill",
    r_reference="metafor::trimfill",
    phase=23,
    extra=None,
    default_params={"method": "REML"},
)

META_REGRESSION_SPEC = MethodSpec(
    method_id="meta_regression",
    label_fr="Méta-régression",
    family="meta",
    engine="r",
    outcome_types=["continuous"],
    predictor_types=["continuous", "categorical"],
    min_sample_size=3,
    assumptions=[
        "Indépendance des études",
        "Modérateurs mesurés sans erreur majeure",
        "Puissance limitée si peu d'études par modérateur",
        "Association au niveau étude != association individuelle (risque d'erreur écologique)",
    ],
    reference_impl="metafor::rma (mods)",
    r_reference="metafor::rma",
    phase=23,
    extra=None,
    default_params={"method": "REML"},
)


def _ensure_column(df: pd.DataFrame, column: str, role: str) -> None:
    if not isinstance(column, str) or not column:
        raise InvalidMethodInputError(f"Le paramètre '{role}' doit être une chaîne non vide.")
    if column not in df.columns:
        raise InvalidMethodInputError(f"Colonne {role} '{column}' absente des données.")


def _normalize_method(method: Any) -> str:
    if not isinstance(method, str) or not method.strip():
        raise InvalidMethodInputError("Le paramètre 'method' doit être une chaîne non vide.")
    normalized = method.strip().upper()
    allowed = {"REML", "DL", "PM", "ML", "EB", "HS", "SJ", "HE", "GENQ", "FE"}
    if normalized not in allowed:
        raise InvalidMethodInputError(
            f"Méthode non supportée : '{method}'. Choisir parmi : {', '.join(sorted(allowed))}."
        )
    return normalized


def _finite_float_array(series: pd.Series, name: str) -> np.ndarray:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    if np.any(~np.isfinite(values)):
        raise InvalidMethodInputError(
            f"La colonne '{name}' contient des valeurs non numériques ou non finies."
        )
    return values


def _prepare_meta_df(
    df: pd.DataFrame,
    effect: str,
    variance: str | None,
    se: str | None,
    study_labels: str,
    extra_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    if not isinstance(df, pd.DataFrame):
        raise InvalidMethodInputError("Le paramètre 'df' doit être un pandas DataFrame.")
    _ensure_column(df, effect, "effect")
    _ensure_column(df, study_labels, "study_labels")

    if (variance is None or (isinstance(variance, str) and not variance)) and (
        se is None or (isinstance(se, str) and not se)
    ):
        raise InvalidMethodInputError(
            "Fournir 'variance' ou 'se' (au moins un des deux est requis)."
        )
    if variance is not None and not (isinstance(variance, str) and not variance):
        _ensure_column(df, variance, "variance")
    else:
        variance = None
    if se is not None and not (isinstance(se, str) and not se):
        _ensure_column(df, se, "se")
    else:
        se = None

    keep_cols = [study_labels, effect]
    if variance is not None:
        keep_cols.append(variance)
    if se is not None and se not in keep_cols:
        keep_cols.append(se)
    for col in extra_columns or []:
        _ensure_column(df, col, "moderator")
        if col not in keep_cols:
            keep_cols.append(col)

    clean = df[keep_cols].dropna().copy()
    if len(clean) < 3:
        raise InvalidMethodInputError(
            "Cette analyse requiert au moins 3 études avec données complètes."
        )

    preprocessing: list[str] = []
    execution_log: list[str] = []
    n_dropped = len(df) - len(clean)
    if n_dropped > 0:
        msg = f"Suppression de {n_dropped} lignes avec valeurs manquantes."
        preprocessing.append(msg)
        execution_log.append(msg)

    labels = clean[study_labels].astype(str).tolist()
    yi = _finite_float_array(clean[effect], effect)
    _ = yi
    if variance is not None:
        vi = _finite_float_array(clean[variance], variance)
        if np.any(vi <= 0):
            raise InvalidMethodInputError(
                f"La colonne de variance '{variance}' doit contenir uniquement des valeurs > 0."
            )
    else:
        assert se is not None
        sei = _finite_float_array(clean[se], se)
        if np.any(sei <= 0):
            raise InvalidMethodInputError(
                f"La colonne d'erreur standard '{se}' doit contenir uniquement des valeurs > 0."
            )

    return clean, labels, preprocessing, execution_log


def _few_studies_warning(k: int) -> list[str]:
    if k < _FEW_STUDIES_THRESHOLD:
        return [_FEW_STUDIES_WARNING]
    return []


def _few_studies_diagnostic(k: int) -> list[DiagnosticFinding]:
    if k < _FEW_STUDIES_THRESHOLD:
        return [
            DiagnosticFinding(
                code="FEW_STUDIES",
                severity=Severity.INFORMATION,
                message=_FEW_STUDIES_WARNING,
                details={"k": k, "threshold": _FEW_STUDIES_THRESHOLD},
            )
        ]
    return []


def run_egger_test(
    df: pd.DataFrame,
    effect: str,
    variance: str | None = None,
    se: str | None = None,
    study_labels: str = "study",
    method: str = "REML",
) -> AnalysisResult:
    """Test d'Egger pour l'asymétrie du funnel plot (``metafor::regtest``)."""
    method_norm = _normalize_method(method)
    clean, _, preprocessing, execution_log = _prepare_meta_df(df, effect, variance, se, study_labels)
    params = {"effect": effect, "variance": variance, "se": se, "method": method_norm}
    raw = call_r_script_with_data("meta_egger.R", clean, params)
    if not isinstance(raw, dict) or raw.get("error"):
        raise StatisticalIDEError(f"Erreur R (meta_egger) : {(raw or {}).get('error', raw)}")

    k = int(raw["k"])
    execution_log.append(f"Test d'Egger calculé via metafor::regtest sur {k} études.")
    warnings = _few_studies_warning(k)
    return AnalysisResult(
        method=EGGER_SPEC.method_id,
        dataset_id="",
        variables={
            effect: {"role": "effect"},
            study_labels: {"role": "study_label"},
            **({variance: {"role": "variance"}} if variance else {}),
            **({se: {"role": "se"}} if se and se != variance else {}),
        },
        sample_size=k,
        preprocessing=preprocessing,
        estimates={"egger_z": float(raw["zval"]), "limit_estimate": float(raw["limit_b"])},
        standard_errors={},
        confidence_intervals={"limit_estimate": (float(raw["limit_ci_lb"]), float(raw["limit_ci_ub"]))},
        p_values={"egger_test": float(raw["pval"])},
        model_metrics={
            "method_family": EGGER_SPEC.family,
            "method": method_norm,
            "k": k,
            "z": float(raw["zval"]),
            "p_value": float(raw["pval"]),
            "predictor": raw.get("predictor"),
            "model": raw.get("model"),
        },
        diagnostics=_few_studies_diagnostic(k),
        warnings=warnings,
        assumptions_checked=list(EGGER_SPEC.assumptions),
        generated_code=_generate_bias_code({"function": "run_egger_test", "effect": effect, "variance": variance, "se": se, "study_labels": study_labels, "method": method_norm}),
        execution_log=execution_log,
        software_versions={"r": raw.get("r_version"), "metafor": raw.get("metafor_version"), "pandas": pd.__version__},
    )


def run_trim_and_fill(
    df: pd.DataFrame,
    effect: str,
    variance: str | None = None,
    se: str | None = None,
    study_labels: str = "study",
    method: str = "REML",
) -> AnalysisResult:
    """Méthode trim-and-fill (``metafor::trimfill``)."""
    method_norm = _normalize_method(method)
    clean, labels, preprocessing, execution_log = _prepare_meta_df(df, effect, variance, se, study_labels)
    params = {"effect": effect, "variance": variance, "se": se, "method": method_norm}
    raw = call_r_script_with_data("meta_trimfill.R", clean, params)
    if not isinstance(raw, dict) or raw.get("error"):
        raise StatisticalIDEError(f"Erreur R (meta_trimfill) : {(raw or {}).get('error', raw)}")

    k = int(raw["k"])
    k0 = int(raw["k0"])
    fill = [bool(x) for x in (raw.get("fill") or [])]
    yi = [float(x) for x in (raw.get("yi") or [])]
    vi = [float(x) for x in (raw.get("vi") or [])]
    if len(fill) != len(yi):
        fill = [False] * len(clean) + [True] * (len(yi) - len(clean))
    study_rows = []
    for i, (y, v, is_fill) in enumerate(zip(yi, vi, fill, strict=False)):
        label = labels[i] if i < len(labels) else f"Filled {i - len(labels) + 1}"
        study_rows.append({"study": label, "effect": y, "variance": v, "se": float(math.sqrt(v)), "filled": is_fill})

    execution_log.append(f"Trim-and-fill calculé via metafor::trimfill sur {k} études (k0={k0}).")
    warnings = _few_studies_warning(k)
    return AnalysisResult(
        method=TRIM_FILL_SPEC.method_id,
        dataset_id="",
        variables={
            effect: {"role": "effect"},
            study_labels: {"role": "study_label"},
            **({variance: {"role": "variance"}} if variance else {}),
            **({se: {"role": "se"}} if se and se != variance else {}),
        },
        sample_size=k,
        preprocessing=preprocessing,
        estimates={"combined_effect_adjusted": float(raw["estimate"])},
        standard_errors={"combined_effect_adjusted": float(raw["se"])},
        confidence_intervals={"combined_effect_adjusted": (float(raw["ci_lb"]), float(raw["ci_ub"]))},
        p_values={"combined_effect_adjusted": float(raw["pval"])},
        model_metrics={
            "method_family": TRIM_FILL_SPEC.family,
            "method": method_norm,
            "k": k,
            "k0": k0,
            "side": raw.get("side"),
            "tau2": float(raw.get("tau2", 0.0) or 0.0),
            "i2": float(raw.get("i2", 0.0) or 0.0),
            "q": float(raw["q"]),
            "q_df": int(raw["q_df"]),
            "q_pvalue": float(raw["q_pval"]),
            "tables": {"studies": study_rows},
        },
        diagnostics=_few_studies_diagnostic(k),
        warnings=warnings,
        assumptions_checked=list(TRIM_FILL_SPEC.assumptions),
        generated_code=_generate_bias_code({"function": "run_trim_and_fill", "effect": effect, "variance": variance, "se": se, "study_labels": study_labels, "method": method_norm}),
        execution_log=execution_log,
        software_versions={"r": raw.get("r_version"), "metafor": raw.get("metafor_version"), "pandas": pd.__version__},
    )


def run_meta_regression(
    df: pd.DataFrame,
    effect: str,
    moderators: list[str] | str,
    variance: str | None = None,
    se: str | None = None,
    study_labels: str = "study",
    method: str = "REML",
) -> AnalysisResult:
    """Méta-régression avec modérateurs (``metafor::rma``)."""
    if isinstance(moderators, str):
        moderators = [moderators]
    if not isinstance(moderators, list) or not moderators:
        raise InvalidMethodInputError("Le paramètre 'moderators' doit contenir au moins une colonne.")
    moderators = [str(m) for m in moderators]
    method_norm = _normalize_method(method)

    clean, _, preprocessing, execution_log = _prepare_meta_df(
        df, effect, variance, se, study_labels, extra_columns=moderators
    )
    params = {
        "effect": effect,
        "variance": variance,
        "se": se,
        "method": method_norm,
        "moderators": moderators,
    }
    raw = call_r_script_with_data("meta_regression.R", clean, params)
    if not isinstance(raw, dict) or raw.get("error"):
        raise StatisticalIDEError(f"Erreur R (meta_regression) : {(raw or {}).get('error', raw)}")

    coef_rows = raw.get("coefficients")
    if isinstance(coef_rows, dict):
        coef_rows = [coef_rows]
    coef_rows = list(coef_rows or [])

    estimates: dict[str, float] = {}
    standard_errors: dict[str, float] = {}
    confidence_intervals: dict[str, tuple[float, float]] = {}
    p_values: dict[str, float] = {}
    table: list[dict[str, Any]] = []
    for row in coef_rows:
        term = str(row["term"])
        est = float(row["estimate"])
        se_val = float(row["se"])
        estimates[term] = est
        standard_errors[term] = se_val
        confidence_intervals[term] = (float(row["ci_lb"]), float(row["ci_ub"]))
        p_values[term] = float(row["pval"])
        table.append({
            "term": term,
            "estimate": est,
            "se": se_val,
            "zval": float(row["zval"]),
            "p_value": float(row["pval"]),
            "ci_lower": float(row["ci_lb"]),
            "ci_upper": float(row["ci_ub"]),
        })

    k = int(raw["k"])
    execution_log.append(f"Méta-régression calculée via metafor::rma sur {k} études.")
    warnings = _few_studies_warning(k)
    warnings.append(
        "Association au niveau étude : une méta-régression ne prouve pas une association au niveau individuel (risque d'erreur écologique)."
    )

    variables: dict[str, dict[str, str]] = {
        effect: {"role": "effect"},
        study_labels: {"role": "study_label"},
    }
    if variance is not None:
        variables[variance] = {"role": "variance"}
    if se is not None and se != variance:
        variables[se] = {"role": "se"}
    for mod in moderators:
        variables[mod] = {"role": "moderator"}

    generated = _generate_bias_code({
        "function": "run_meta_regression",
        "effect": effect,
        "variance": variance,
        "se": se,
        "study_labels": study_labels,
        "moderators": moderators,
        "method": method_norm,
    })

    return AnalysisResult(
        method=META_REGRESSION_SPEC.method_id,
        dataset_id="",
        variables=variables,
        sample_size=k,
        preprocessing=preprocessing,
        estimates=estimates,
        standard_errors=standard_errors,
        confidence_intervals=confidence_intervals,
        p_values=p_values,
        model_metrics={
            "method_family": META_REGRESSION_SPEC.family,
            "method": method_norm,
            "k": k,
            "tau2": float(raw.get("tau2", 0.0) or 0.0),
            "i2": float(raw.get("i2", 0.0) or 0.0),
            "r2": float(raw.get("r2", 0.0) or 0.0),
            "q": float(raw.get("q", 0.0) or 0.0),
            "q_df": int(raw.get("q_df", 0) or 0),
            "q_pvalue": float(raw.get("q_pval", 1.0) or 1.0),
            "qm": float(raw.get("qm", 0.0) or 0.0),
            "qm_df": int(raw.get("qm_df", 0) or 0),
            "qm_pvalue": float(raw.get("qm_pval", 1.0) or 1.0),
            "moderators": moderators,
            "tables": {"coefficients": table},
        },
        diagnostics=_few_studies_diagnostic(k),
        warnings=warnings,
        assumptions_checked=list(META_REGRESSION_SPEC.assumptions),
        generated_code=generated,
        execution_log=execution_log,
        software_versions={"r": raw.get("r_version"), "metafor": raw.get("metafor_version"), "pandas": pd.__version__},
    )


def _generate_bias_code(params: dict[str, Any]) -> str:
    function_name = params.get("function", "run_egger_test")
    if function_name == "run_meta_regression":
        return f'''# Méta-régression (metafor)
import pandas as pd
from app.meta.bias import run_meta_regression

df = pd.read_csv("donnees.csv")
result = run_meta_regression(
    df,
    effect={params.get("effect")!r},
    variance={params.get("variance")!r},
    se={params.get("se")!r},
    study_labels={params.get("study_labels")!r},
    moderators={params.get("moderators")!r},
    method={params.get("method")!r},
)
print(result.estimates)
'''
    return f'''# Biais de publication (metafor)
import pandas as pd
from app.meta.bias import {function_name}

df = pd.read_csv("donnees.csv")
result = {function_name}(
    df,
    effect={params.get("effect")!r},
    variance={params.get("variance")!r},
    se={params.get("se")!r},
    study_labels={params.get("study_labels")!r},
    method={params.get("method")!r},
)
print(result.estimates)
print(result.p_values)
'''


register_method(EGGER_SPEC, run_egger_test)
register_method(TRIM_FILL_SPEC, run_trim_and_fill)
register_method(META_REGRESSION_SPEC, run_meta_regression)
register_codegen(EGGER_SPEC.method_id, _generate_bias_code)
register_codegen(TRIM_FILL_SPEC.method_id, _generate_bias_code)
register_codegen(META_REGRESSION_SPEC.method_id, _generate_bias_code)
