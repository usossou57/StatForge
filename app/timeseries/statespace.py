"""Modèles d'espace d'état / filtre de Kalman (Phase 22 T22.6).

Ce module expose :
- ``run_local_level_model`` : modèle de niveau local (random walk + bruit).
- ``run_unobserved_components`` : composantes non observées (niveau, tendance,
  saisonnalité) via ``statsmodels.tsa.statespace.structural.UnobservedComponents``.

Convention temporelle Phase 22 : colonne datetime régulière (``D``, ``W``,
``M``, ``Q`` ou ``Y``), valeurs manquantes internes rejetées, rognage
début/fin.
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
import pandas as pd

from app.diagnostics.checks_timeseries import (
    TIME_SERIES_ALPHA,
    check_arima_convergence,
    check_residual_autocorrelation,
)
from app.errors import DependencyMissingError, InvalidMethodInputError
from app.results.codegen import register_codegen
from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, register_method
from app.timeseries.validation import validate_timeseries_inputs

LOCAL_LEVEL_SPEC = MethodSpec(
    method_id="local_level_model",
    label_fr="Modèle de niveau local (espace d'état)",
    family="timeseries",
    engine="python",
    outcome_types=["continuous"],
    predictor_types=[],
    min_sample_size=10,
    assumptions=[
        "Série indexée par une colonne datetime régulière",
        "Fréquence constante déclarée (D, W, M, Q ou Y)",
        "Niveau latent suivant une marche aléatoire",
        "Résidus standardisés sans autocorrélation (Ljung-Box)",
    ],
    reference_impl="statsmodels.tsa.statespace.structural.UnobservedComponents",
    r_reference="stats::StructTS",
    phase=22,
    extra=None,
    default_params={},
)

UNOBSERVED_COMPONENTS_SPEC = MethodSpec(
    method_id="unobserved_components",
    label_fr="Composantes non observées (espace d'état / Kalman)",
    family="timeseries",
    engine="python",
    outcome_types=["continuous"],
    predictor_types=[],
    min_sample_size=10,
    assumptions=[
        "Série indexée par une colonne datetime régulière",
        "Fréquence constante déclarée (D, W, M, Q ou Y)",
        "Structure niveau/tendance/saisonnalité correctement spécifiée",
        "Résidus standardisés sans autocorrélation (Ljung-Box)",
    ],
    reference_impl="statsmodels.tsa.statespace.structural.UnobservedComponents",
    r_reference="stats::StructTS",
    phase=22,
    extra=None,
    default_params={
        "level": "local level",
        "trend": False,
        "seasonal": None,
    },
)

LJUNG_BOX_MAX_LAGS = 10

_VALID_LEVELS = {
    "local level",
    "random walk",
    "fixed intercept",
    "local linear trend",
    "random walk with drift",
    "local linear deterministic trend",
    "smooth trend",
    "random trend",
}


def _validate_level(value: Any) -> str | bool:
    """Valide le paramètre ``level`` pour UnobservedComponents."""
    if isinstance(value, bool):
        return value
    if not isinstance(value, str) or not value.strip():
        raise InvalidMethodInputError(
            "Le paramètre 'level' doit être un booléen ou une chaîne parmi : "
            + ", ".join(sorted(_VALID_LEVELS))
            + "."
        )
    normalized = value.strip().lower()
    if normalized not in _VALID_LEVELS:
        raise InvalidMethodInputError(
            f"Niveau invalide : {value!r}. Valeurs autorisées : "
            + ", ".join(sorted(_VALID_LEVELS))
            + " (ou booléen)."
        )
    return normalized


def _validate_trend(value: Any) -> bool:
    """Valide le paramètre ``trend``."""
    if isinstance(value, bool):
        return value
    raise InvalidMethodInputError(
        "Le paramètre 'trend' doit être un booléen (true/false)."
    )


def _validate_seasonal(value: Any) -> int | None:
    """Valide le paramètre ``seasonal`` (période saisonnière)."""
    if value is None or value is False:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise InvalidMethodInputError(
            "Le paramètre 'seasonal' doit être null ou un entier supérieur ou égal à 2."
        )
    integer = int(value)
    if integer < 2:
        raise InvalidMethodInputError(
            "Le paramètre 'seasonal' doit être un entier supérieur ou égal à 2 "
            f"(reçu : {integer})."
        )
    return integer


def _finite_or_none(value: Any) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _convergence_status(fit_result: Any) -> tuple[bool | None, Any]:
    mle_retvals = getattr(fit_result, "mle_retvals", None)
    converged: bool | None = None
    status: Any = None
    if isinstance(mle_retvals, dict):
        converged_raw = mle_retvals.get("converged", mle_retvals.get("success"))
        status = mle_retvals.get("status")
        if converged_raw is not None:
            converged = bool(converged_raw)
    elif mle_retvals is not None:
        converged_raw = getattr(
            mle_retvals, "success", getattr(mle_retvals, "converged", None)
        )
        status = getattr(mle_retvals, "status", None)
        if converged_raw is not None:
            converged = bool(converged_raw)
    return converged, status


def _extract_parameters(
    fit_result: Any,
) -> tuple[
    dict[str, float],
    dict[str, float],
    dict[str, float],
    dict[str, tuple[float, float]],
    list[str],
]:
    names = list(getattr(fit_result, "param_names", None) or [])
    params = np.asarray(fit_result.params, dtype=float).ravel()
    bse = np.asarray(getattr(fit_result, "bse", []), dtype=float).ravel()
    pvalues = np.asarray(getattr(fit_result, "pvalues", []), dtype=float).ravel()
    conf_int = np.asarray(fit_result.conf_int(), dtype=float)
    if conf_int.ndim == 1 and conf_int.size == params.size * 2:
        conf_int = conf_int.reshape(params.size, 2)

    estimates: dict[str, float] = {}
    standard_errors: dict[str, float] = {}
    p_values_dict: dict[str, float] = {}
    confidence_intervals: dict[str, tuple[float, float]] = {}
    omitted: list[str] = []

    for index in range(params.size):
        name = str(names[index]) if index < len(names) else f"param_{index}"
        value = float(params[index])
        if math.isfinite(value):
            estimates[name] = value
        else:
            omitted.append(name)
            continue
        if index < bse.size and math.isfinite(float(bse[index])):
            standard_errors[name] = float(bse[index])
        if index < pvalues.size and math.isfinite(float(pvalues[index])):
            p_values_dict[name] = float(pvalues[index])
        if index < conf_int.shape[0]:
            lower = float(conf_int[index, 0])
            upper = float(conf_int[index, 1])
            if math.isfinite(lower) and math.isfinite(upper):
                confidence_intervals[name] = (lower, upper)
    return estimates, standard_errors, p_values_dict, confidence_intervals, omitted


def _compute_ljung_box(
    residuals: np.ndarray,
    model_df: int,
) -> dict[str, Any]:
    from statsmodels.stats.diagnostic import acorr_ljungbox

    values = np.asarray(residuals, dtype=float).ravel()
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise InvalidMethodInputError(
            "Les résidus du modèle d'espace d'état sont vides ou non finis : "
            "le diagnostic de Ljung-Box ne peut pas être calculé."
        )

    lags = min(LJUNG_BOX_MAX_LAGS, max(1, values.size // 5))
    if lags <= model_df:
        lags = model_df + 1
    if lags > values.size - 1:
        raise InvalidMethodInputError(
            "Observations insuffisantes pour le diagnostic de Ljung-Box : "
            f"{int(values.size)} résidus pour {lags} décalages requis "
            f"(paramètres ajustés : {model_df})."
        )

    table = acorr_ljungbox(
        values,
        lags=[lags],
        model_df=model_df,
        return_df=True,
    )
    return {
        "statistic": float(table["lb_stat"].iloc[0]),
        "p_value": float(table["lb_pvalue"].iloc[0]),
        "lags": int(lags),
        "model_df": int(model_df),
        "alpha": TIME_SERIES_ALPHA,
    }


def _statespace_table(series: pd.Series, fit_result: Any) -> list[dict[str, Any]]:
    fitted = np.asarray(getattr(fit_result, "fittedvalues", []), dtype=float).ravel()
    resid = np.asarray(getattr(fit_result, "resid", []), dtype=float).ravel()
    rows: list[dict[str, Any]] = []
    index = list(series.index)
    n = len(series)
    for i in range(n):
        rows.append(
            {
                "date": str(index[i]),
                "observed": float(series.iloc[i]),
                "fitted": float(fitted[i]) if i < fitted.size and math.isfinite(float(fitted[i])) else None,
                "residual": float(resid[i]) if i < resid.size and math.isfinite(float(resid[i])) else None,
            }
        )
    return rows


def _run_statespace(
    *,
    spec: MethodSpec,
    method_name: str,
    df: pd.DataFrame,
    time: str,
    value: str,
    level: str | bool,
    trend: bool,
    seasonal: int | None,
    code_params: dict[str, Any],
) -> AnalysisResult:
    try:
        import statsmodels
        from statsmodels.tsa.statespace.structural import UnobservedComponents
    except ImportError as exc:
        raise DependencyMissingError("statsmodels") from exc

    validated = validate_timeseries_inputs(df, time, value)
    series = validated.series.astype(float)
    n_obs = len(series)
    if n_obs < spec.min_sample_size:
        raise InvalidMethodInputError(
            f"Observations insuffisantes : {n_obs} "
            f"(minimum requis : {spec.min_sample_size})."
        )
    if series.nunique(dropna=False) <= 1:
        raise InvalidMethodInputError(
            f"La série '{value}' est constante : le modèle d'espace d'état "
            "n'est pas identifiable."
        )
    if seasonal is not None and n_obs < 2 * seasonal:
        raise InvalidMethodInputError(
            "Observations insuffisantes pour une composante saisonnière de "
            f"période {seasonal} : {n_obs} observations disponibles "
            f"(minimum requis : {2 * seasonal})."
        )

    preprocessing = list(validated.preprocessing)
    execution_log = [
        (
            f"Série temporelle validée : {n_obs} observations, "
            f"fréquence {validated.frequency}."
        )
    ]

    model_kwargs: dict[str, Any] = {
        "level": level,
        "trend": trend,
        "seasonal": seasonal,
    }

    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        try:
            model = UnobservedComponents(series, **model_kwargs)
            fit_result = model.fit(disp=False)
        except (ValueError, TypeError, np.linalg.LinAlgError, RuntimeError) as exc:
            raise InvalidMethodInputError(
                "Le modèle d'espace d'état n'a pas pu être estimé avec ces "
                f"paramètres : {exc}"
            ) from exc

    convergence_messages = [
        str(record.message)
        for record in records
        if "converge" in str(record.message).lower() or "convergence" in str(record.message).lower()
    ]
    other_messages = [str(record.message) for record in records if str(record.message) not in convergence_messages]

    (
        estimates,
        standard_errors,
        p_values,
        confidence_intervals,
        omitted_parameters,
    ) = _extract_parameters(fit_result)

    warnings_list = list(dict.fromkeys([*convergence_messages, *other_messages]))
    if omitted_parameters:
        warnings_list.append(
            "Paramètres non finis exclus des résultats : "
            + ", ".join(omitted_parameters)
            + "."
        )

    converged, convergence_flag = _convergence_status(fit_result)
    if converged is False:
        execution_log.append(
            "L'optimiseur du modèle d'espace d'état n'a pas convergé "
            f"(status={convergence_flag})."
        )

    diagnostics = check_arima_convergence(
        fit_result,
        optimization_warnings=convergence_messages,
    )
    for finding in diagnostics:
        if finding.code == "NONCONVERGENCE":
            finding.details["model"] = "statespace"
            finding.message = finding.message.replace(
                "modèle ARIMA", "modèle d'espace d'état"
            )

    resid = np.asarray(getattr(fit_result, "resid", []), dtype=float)
    model_df = len(estimates)
    ljung_box = _compute_ljung_box(resid, model_df=model_df)
    diagnostics.extend(
        check_residual_autocorrelation(
            statistic=ljung_box["statistic"],
            p_value=ljung_box["p_value"],
            lags=ljung_box["lags"],
            model_df=ljung_box["model_df"],
            alpha=TIME_SERIES_ALPHA,
            variable=value,
        )
    )

    log_likelihood = _finite_or_none(getattr(fit_result, "llf", None))
    aic = _finite_or_none(getattr(fit_result, "aic", None))
    bic = _finite_or_none(getattr(fit_result, "bic", None))

    execution_log.append(
        f"Modèle d'espace d'état ajusté ({method_name}, level={level!r}, "
        f"trend={trend!r}, seasonal={seasonal!r}) : n_obs={n_obs}, "
        f"log-vraisemblance={log_likelihood if log_likelihood is not None else 'non finie'}."
    )
    execution_log.append(
        "Diagnostic de Ljung-Box des résidus : "
        f"Q={ljung_box['statistic']:.6f}, p-value={ljung_box['p_value']:.6f}, "
        f"lags={ljung_box['lags']}, model_df={ljung_box['model_df']}."
    )

    fitted_table = _statespace_table(series, fit_result)

    model_metrics: dict[str, Any] = {
        "method_family": spec.family,
        "model": method_name,
        "level": level,
        "trend": trend,
        "seasonal": seasonal,
        "n_obs_used": n_obs,
        "n_obs_dropped": validated.n_obs_dropped,
        "frequency": validated.frequency,
        "raw_frequency": validated.raw_frequency,
        "log_likelihood": log_likelihood,
        "aic": aic,
        "bic": bic,
        "converged": converged,
        "convergence_status": convergence_flag,
        "ljung_box": ljung_box,
        "tables": {
            "fitted_values": fitted_table,
        },
    }

    generated_code = _generate_statespace_code(code_params)

    return AnalysisResult(
        method=spec.method_id,
        dataset_id="",
        variables={time: {"role": "time"}, value: {"role": "value"}},
        sample_size=n_obs,
        preprocessing=preprocessing,
        estimates=estimates,
        standard_errors=standard_errors,
        confidence_intervals=confidence_intervals,
        p_values=p_values,
        model_metrics=model_metrics,
        diagnostics=diagnostics,
        warnings=warnings_list,
        assumptions_checked=list(spec.assumptions),
        generated_code=generated_code,
        execution_log=execution_log,
        software_versions={
            "statsmodels": statsmodels.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    )


def _generate_statespace_code(params: dict[str, Any]) -> str:
    time = str(params.get("time", "date"))
    value = str(params.get("value", "value"))
    level = params.get("level", "local level")
    trend = bool(params.get("trend", False))
    seasonal = params.get("seasonal", None)
    seasonal_literal = "None" if seasonal is None else str(int(seasonal))
    method_name = str(params.get("method_name", "unobserved_components"))
    title = "niveau local" if method_name == "local_level_model" else "composantes non observées"
    return f'''import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.structural import UnobservedComponents
from statsmodels.stats.diagnostic import acorr_ljungbox

# 1. Chargement et mise en forme de la série
df = pd.read_csv("donnees.csv")
df[{time!r}] = pd.to_datetime(df[{time!r}])
df = df.dropna(subset=[{time!r}, {value!r}]).sort_values({time!r})
series = pd.Series(
    df[{value!r}].to_numpy(dtype=float),
    index=pd.DatetimeIndex(df[{time!r}]),
    name={value!r},
)

# 2. Ajustement du modèle d'espace d'état ({title})
model = UnobservedComponents(
    series,
    level={level!r},
    trend={trend!r},
    seasonal={seasonal_literal},
)
fit = model.fit(disp=False)
print("Modèle d'espace d'état ajusté.")
print(fit.params)

# 3. Diagnostic de Ljung-Box sur les résidus
resid = np.asarray(fit.resid, dtype=float)
resid = resid[np.isfinite(resid)]
model_df = len(fit.params)
lags = min({LJUNG_BOX_MAX_LAGS}, max(1, len(resid) // 5))
if lags <= model_df:
    lags = model_df + 1
if lags < len(resid):
    lb = acorr_ljungbox(resid, lags=[lags], model_df=model_df, return_df=True)
    print("Ljung-Box :")
    print(lb.to_string(index=False))
'''


def run_local_level_model(
    df: pd.DataFrame,
    time: str,
    value: str,
) -> AnalysisResult:
    """Ajuste un modèle de niveau local (espace d'état / filtre de Kalman).

    Le modèle correspond à ``UnobservedComponents(level='local level')``
    (niveau aléatoire + bruit d'observation).
    """
    return _run_statespace(
        spec=LOCAL_LEVEL_SPEC,
        method_name="local_level_model",
        df=df,
        time=time,
        value=value,
        level="local level",
        trend=False,
        seasonal=None,
        code_params={
            "time": time,
            "value": value,
            "level": "local level",
            "trend": False,
            "seasonal": None,
            "method_name": "local_level_model",
        },
    )


def run_unobserved_components(
    df: pd.DataFrame,
    time: str,
    value: str,
    level: str | bool = "local level",
    trend: bool = False,
    seasonal: int | None = None,
) -> AnalysisResult:
    """Ajuste un modèle de composantes non observées.

    Args:
        df: DataFrame contenant les données.
        time: Colonne temporelle datetime.
        value: Colonne numérique à modéliser.
        level: Spécification du niveau (booléen ou nom statsmodels, ex.
            ``"local level"``, ``"local linear trend"``).
        trend: Indique si une tendance doit être incluse.
        seasonal: Période saisonnière (entier >= 2) ou ``None``.

    Returns:
        ``AnalysisResult`` avec paramètres, diagnostics de convergence et
        Ljung-Box sur les résidus.
    """
    level_validated = _validate_level(level)
    trend_validated = _validate_trend(trend)
    seasonal_validated = _validate_seasonal(seasonal)

    return _run_statespace(
        spec=UNOBSERVED_COMPONENTS_SPEC,
        method_name="unobserved_components",
        df=df,
        time=time,
        value=value,
        level=level_validated,
        trend=trend_validated,
        seasonal=seasonal_validated,
        code_params={
            "time": time,
            "value": value,
            "level": level_validated,
            "trend": trend_validated,
            "seasonal": seasonal_validated,
            "method_name": "unobserved_components",
        },
    )


register_method(LOCAL_LEVEL_SPEC, run_local_level_model)
register_codegen(LOCAL_LEVEL_SPEC.method_id, _generate_statespace_code)

register_method(UNOBSERVED_COMPONENTS_SPEC, run_unobserved_components)
register_codegen(UNOBSERVED_COMPONENTS_SPEC.method_id, _generate_statespace_code)
