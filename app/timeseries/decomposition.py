"""Décomposition STL et lissage exponentiel de Holt-Winters (Phase 22 T22.1)."""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
import pandas as pd

from app.diagnostics.checks_timeseries import (
    check_exponential_smoothing_convergence,
)
from app.errors import DependencyMissingError, InvalidMethodInputError
from app.results.codegen import register_codegen
from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, register_method
from app.timeseries.validation import validate_timeseries_inputs

STL_SPEC = MethodSpec(
    method_id="stl_decomposition",
    label_fr="Décomposition STL d'une série temporelle",
    family="timeseries",
    engine="python",
    outcome_types=["continuous"],
    predictor_types=[],
    min_sample_size=4,
    assumptions=[
        "Série indexée par une colonne datetime régulière",
        "Fréquence constante déclarée (D, W, M, Q ou Y)",
        "Saisonnalité de période entière connue",
    ],
    reference_impl="statsmodels.tsa.seasonal.STL",
    r_reference="stats::stl",
    phase=22,
    extra=None,
    default_params={"period": 12},
)

HOLT_WINTERS_SPEC = MethodSpec(
    method_id="holt_winters",
    label_fr="Lissage exponentiel de Holt-Winters",
    family="timeseries",
    engine="python",
    outcome_types=["continuous"],
    predictor_types=[],
    min_sample_size=4,
    assumptions=[
        "Série indexée par une colonne datetime régulière",
        "Fréquence constante déclarée (D, W, M, Q ou Y)",
        "Composante saisonnière de période connue si seasonal est activée",
    ],
    reference_impl="statsmodels.tsa.holtwinters.ExponentialSmoothing",
    r_reference="forecast::hw / stats::HoltWinters",
    phase=22,
    extra=None,
    default_params={
        "seasonal_periods": None,
        "trend": "add",
        "seasonal": "add",
    },
)


def _validate_period(period: int, name: str = "period") -> int:
    """Valide qu'une période est un entier au moins égal à 2."""
    if isinstance(period, bool) or not isinstance(period, (int, np.integer)):
        raise InvalidMethodInputError(
            f"Le paramètre '{name}' doit être un entier supérieur ou égal à 2."
        )
    period_int = int(period)
    if period_int < 2:
        raise InvalidMethodInputError(
            f"Le paramètre '{name}' doit être supérieur ou égal à 2 "
            f"(valeur reçue : {period_int})."
        )
    return period_int


def _normalize_component(value: str | None, name: str) -> str | None:
    """Normalise et valide une composante de lissage (trend ou seasonal)."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise InvalidMethodInputError(
            f"Le paramètre '{name}' doit valoir None, 'add' ou 'mul'."
        )
    normalized = value.strip().lower()
    aliases = {
        "add": "add",
        "additive": "add",
        "mul": "mul",
        "multiplicative": "mul",
    }
    if normalized not in aliases:
        raise InvalidMethodInputError(
            f"Valeur invalide pour '{name}' : {value!r}. "
            "Valeurs autorisées : None, 'add', 'mul'."
        )
    return aliases[normalized]


def _next_odd(value: float) -> int:
    """Retourne le plus petit entier impair strictement supérieur à ``value``."""
    candidate = math.floor(value) + 1
    if candidate % 2 == 0:
        candidate += 1
    return candidate


def _stl_parameters(period: int) -> dict[str, Any]:
    """Paramètres STL alignés sur les valeurs par défaut de ``stats::stl``.

    R utilise ``s.window = 7 + 4 * period`` et des degrés LOESS
    ``(seasonal=0, trend=1, low_pass=1)``. Ces valeurs permettent une
    validation numérique directe contre ``stats::stl``. Les fenêtres ``trend``
    et ``low_pass`` suivent les formules par défaut de statsmodels, identiques
    à celles de R.
    """
    seasonal_window = 7 + 4 * period
    trend_window = _next_odd(1.5 * period / (1.0 - 1.5 / seasonal_window))
    low_pass_window = _next_odd(float(period))
    return {
        "seasonal": seasonal_window,
        "trend": trend_window,
        "low_pass": low_pass_window,
        "seasonal_deg": 0,
        "trend_deg": 1,
        "low_pass_deg": 1,
        "seasonal_jump": max(1, math.ceil(seasonal_window / 10)),
        "trend_jump": max(1, math.ceil(trend_window / 10)),
        "low_pass_jump": max(1, math.ceil(low_pass_window / 10)),
    }


def _generate_stl_code(params: dict[str, Any]) -> str:
    """Génère un script Python autonome pour la décomposition STL."""
    time = params.get("time", "date")
    value = params.get("value", "value")
    period = int(params.get("period", 12))
    seasonal_window = 7 + 4 * period
    trend_window = _next_odd(1.5 * period / (1.0 - 1.5 / seasonal_window))
    low_pass_window = _next_odd(float(period))
    seasonal_jump = max(1, math.ceil(seasonal_window / 10))
    trend_jump = max(1, math.ceil(trend_window / 10))
    low_pass_jump = max(1, math.ceil(low_pass_window / 10))
    return f'''import pandas as pd
from statsmodels.tsa.seasonal import STL

# 1. Chargement et mise en forme de la série
df = pd.read_csv("donnees.csv")
df["{time}"] = pd.to_datetime(df["{time}"])
df = df.dropna(subset=["{time}", "{value}"]).sort_values("{time}")
index = pd.DatetimeIndex(df["{time}"])
inferred = pd.infer_freq(index)
if inferred is not None:
    index = pd.DatetimeIndex(index, freq=inferred)
series = pd.Series(df["{value}"].to_numpy(dtype=float), index=index)

# 2. Décomposition STL (fenêtres alignées sur stats::stl)
stl_result = STL(
    series,
    period={period},
    seasonal={seasonal_window},
    trend={trend_window},
    low_pass={low_pass_window},
    seasonal_deg=0,
    trend_deg=1,
    low_pass_deg=1,
    seasonal_jump={seasonal_jump},
    trend_jump={trend_jump},
    low_pass_jump={low_pass_jump},
).fit(inner_iter=2, outer_iter=0)

# 3. Restitution des composantes
decomposition = pd.DataFrame(
    {{
        "observed": stl_result.observed,
        "trend": stl_result.trend,
        "seasonal": stl_result.seasonal,
        "residual": stl_result.resid,
    }}
)
print(decomposition)
'''


def _generate_holt_winters_code(params: dict[str, Any]) -> str:
    """Génère un script Python autonome pour Holt-Winters."""
    time = params.get("time", "date")
    value = params.get("value", "value")
    seasonal_periods = params.get("seasonal_periods")
    trend = params.get("trend", "add")
    seasonal = params.get("seasonal", "add")
    return f'''import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

# 1. Chargement et mise en forme de la série
df = pd.read_csv("donnees.csv")
df["{time}"] = pd.to_datetime(df["{time}"])
df = df.dropna(subset=["{time}", "{value}"]).sort_values("{time}")
index = pd.DatetimeIndex(df["{time}"])
inferred = pd.infer_freq(index)
if inferred is not None:
    index = pd.DatetimeIndex(index, freq=inferred)
series = pd.Series(df["{value}"].to_numpy(dtype=float), index=index)

# 2. Ajustement de Holt-Winters
fit = ExponentialSmoothing(
    series,
    trend={trend!r},
    seasonal={seasonal!r},
    seasonal_periods={seasonal_periods!r},
    initialization_method="estimated",
).fit()

# 3. Paramètres et valeurs ajustées
print("Paramètres de lissage :")
print(fit.params)
fitted = pd.DataFrame(
    {{
        "observed": series,
        "fitted": fit.fittedvalues,
        "residual": fit.resid,
    }}
)
print(fitted)
'''


def run_stl_decomposition(
    df: pd.DataFrame,
    time: str,
    value: str,
    period: int = 12,
) -> AnalysisResult:
    """Exécute une décomposition STL d'une série temporelle.

    STL (Seasonal and Trend decomposition using Loess) décompose la série en
    tendance, composante saisonnière et résidu. La colonne temporelle doit être
    de type datetime avec une fréquence régulière supportée (D, W, M, Q, Y).
    Les fenêtres et degrés LOESS sont alignés sur les valeurs par défaut de
    ``stats::stl`` (``s.window = 7 + 4 * period``, degrés 0/1/1, deux
    itérations internes), ce qui permet une validation numérique directe
    contre R.

    Args:
        df: DataFrame contenant les données.
        time: Nom de la colonne temporelle.
        value: Nom de la colonne numérique des valeurs.
        period: Période de la saisonnalité (entier >= 2, défaut 12).

    Returns:
        ``AnalysisResult`` contenant les composantes dans
        ``model_metrics["tables"]["decomposition"]``.

    Raises:
        DependencyMissingError: Si statsmodels n'est pas installé.
        InvalidMethodInputError: Si les données ou les paramètres ne
            respectent pas la convention temporelle.
    """
    try:
        from statsmodels.tsa.seasonal import STL
    except ImportError as exc:
        raise DependencyMissingError("statsmodels") from exc

    validated = validate_timeseries_inputs(df, time, value)
    period_int = _validate_period(period)
    n_obs = len(validated.series)
    if n_obs < 2 * period_int:
        raise InvalidMethodInputError(
            "Série trop courte pour la décomposition STL : "
            f"{n_obs} observations, au moins {2 * period_int} requises pour "
            f"une période de {period_int}."
        )

    preprocessing = list(validated.preprocessing)
    execution_log = [
        (
            f"Série temporelle validée : {n_obs} observations, "
            f"fréquence {validated.frequency}."
        ),
    ]

    stl_parameters = _stl_parameters(period_int)
    stl_result = STL(validated.series, period=period_int, **stl_parameters).fit(
        inner_iter=2, outer_iter=0
    )

    decomposition_rows: list[dict[str, Any]] = []
    for position, timestamp in enumerate(stl_result.observed.index):
        decomposition_rows.append(
            {
                "time": pd.Timestamp(timestamp).isoformat(),
                "observed": float(stl_result.observed.iloc[position]),
                "trend": float(stl_result.trend.iloc[position]),
                "seasonal": float(stl_result.seasonal.iloc[position]),
                "residual": float(stl_result.resid.iloc[position]),
                "weight": float(stl_result.weights.iloc[position]),
            }
        )

    execution_log.append(f"Décomposition STL effectuée avec period={period_int}.")

    model_metrics: dict[str, Any] = {
        "method_family": STL_SPEC.family,
        "n_obs_used": n_obs,
        "n_obs_dropped": validated.n_obs_dropped,
        "frequency": validated.frequency,
        "raw_frequency": validated.raw_frequency,
        "period": period_int,
        "stl_parameters": stl_parameters,
        "tables": {"decomposition": decomposition_rows},
    }
    generated_code = _generate_stl_code(
        {"time": time, "value": value, "period": period_int}
    )

    return AnalysisResult(
        method=STL_SPEC.method_id,
        dataset_id="",
        variables={time: {"role": "time"}, value: {"role": "value"}},
        sample_size=n_obs,
        preprocessing=preprocessing,
        estimates={},
        standard_errors={},
        confidence_intervals={},
        p_values={},
        model_metrics=model_metrics,
        diagnostics=[],
        warnings=[],
        assumptions_checked=list(STL_SPEC.assumptions),
        generated_code=generated_code,
        execution_log=execution_log,
        software_versions={"statsmodels": "installed"},
    )


def _safe_component_series(
    fit_result: Any,
    attribute: str,
    index: pd.Index,
) -> pd.Series | None:
    """Récupère une composante optionnelle du résultat Holt-Winters."""
    try:
        component = getattr(fit_result, attribute)
    except AttributeError:
        return None
    if component is None:
        return None
    values = np.asarray(component, dtype=float)
    if values.shape[0] != len(index):
        return None
    return pd.Series(values, index=index)


def run_holt_winters(
    df: pd.DataFrame,
    time: str,
    value: str,
    seasonal_periods: int | None = None,
    trend: str | None = "add",
    seasonal: str | None = "add",
) -> AnalysisResult:
    """Ajuste un lissage exponentiel de Holt-Winters sur une série temporelle.

    Args:
        df: DataFrame contenant les données.
        time: Nom de la colonne temporelle.
        value: Nom de la colonne numérique des valeurs.
        seasonal_periods: Période saisonnière (entier >= 2 si ``seasonal``
            est activée).
        trend: Composante de tendance : ``None``, ``"add"`` ou ``"mul"``.
        seasonal: Composante saisonnière : ``None``, ``"add"`` ou ``"mul"``.

    Returns:
        ``AnalysisResult`` contenant les paramètres de lissage dans
        ``estimates`` et les valeurs ajustées dans
        ``model_metrics["tables"]["fitted_values"]``.

    Raises:
        DependencyMissingError: Si statsmodels n'est pas installé.
        InvalidMethodInputError: Si les données ou les paramètres ne
            respectent pas la convention temporelle.
    """
    try:
        import statsmodels
        from statsmodels.tools.sm_exceptions import ConvergenceWarning
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
    except ImportError as exc:
        raise DependencyMissingError("statsmodels") from exc

    validated = validate_timeseries_inputs(df, time, value)
    trend_norm = _normalize_component(trend, "trend")
    seasonal_norm = _normalize_component(seasonal, "seasonal")

    periods: int | None
    if seasonal_norm is not None:
        if seasonal_periods is None:
            raise InvalidMethodInputError(
                "Le paramètre 'seasonal_periods' est requis lorsque "
                "'seasonal' est activé."
            )
        periods = _validate_period(seasonal_periods, "seasonal_periods")
    else:
        periods = None

    series = validated.series
    n_obs = len(series)
    if periods is not None and n_obs < 2 * periods:
        raise InvalidMethodInputError(
            "Série trop courte pour Holt-Winters : "
            f"{n_obs} observations, au moins {2 * periods} requises pour "
            f"{2} cycles complets de période {periods}."
        )
    if n_obs < HOLT_WINTERS_SPEC.min_sample_size:
        raise InvalidMethodInputError(
            f"Observations insuffisantes : {n_obs} "
            f"(minimum requis : {HOLT_WINTERS_SPEC.min_sample_size})."
        )

    uses_multiplicative = trend_norm == "mul" or seasonal_norm == "mul"
    if uses_multiplicative and not bool((series > 0).all()):
        raise InvalidMethodInputError(
            "Les composantes multiplicatives (trend='mul' ou seasonal='mul') "
            "nécessitent une série strictement positive."
        )

    preprocessing = list(validated.preprocessing)
    execution_log = [
        (
            f"Série temporelle validée : {n_obs} observations, "
            f"fréquence {validated.frequency}."
        ),
    ]

    model = ExponentialSmoothing(
        series,
        trend=trend_norm,
        seasonal=seasonal_norm,
        seasonal_periods=periods,
        initialization_method="estimated",
    )
    captured_warnings: list[str] = []
    with warnings.catch_warnings(record=True) as warning_records:
        warnings.simplefilter("always", ConvergenceWarning)
        fit_result = model.fit()
        captured_warnings = [
            str(record.message)
            for record in warning_records
            if issubclass(record.category, ConvergenceWarning)
        ]

    diagnostics = check_exponential_smoothing_convergence(
        fit_result, optimization_warnings=captured_warnings
    )

    params = dict(getattr(fit_result, "params", {}) or {})
    estimates: dict[str, float] = {}
    parameter_map = {
        "smoothing_level": "alpha",
        "smoothing_trend": "beta",
        "smoothing_seasonal": "gamma",
    }
    for source_key, target_key in parameter_map.items():
        raw_value = params.get(source_key)
        if raw_value is None:
            continue
        numeric_value = float(raw_value)
        if math.isfinite(numeric_value):
            estimates[target_key] = numeric_value

    residual = pd.Series(np.asarray(fit_result.resid, dtype=float), index=series.index)
    fitted = pd.Series(
        np.asarray(fit_result.fittedvalues, dtype=float), index=series.index
    )
    level = _safe_component_series(fit_result, "level", series.index)
    trend_component = (
        _safe_component_series(fit_result, "trend", series.index)
        if trend_norm is not None
        else None
    )
    season_component = (
        _safe_component_series(fit_result, "season", series.index)
        if seasonal_norm is not None
        else None
    )

    fitted_rows: list[dict[str, Any]] = []
    for position, timestamp in enumerate(series.index):
        row: dict[str, Any] = {
            "time": pd.Timestamp(timestamp).isoformat(),
            "observed": float(series.iloc[position]),
            "fitted": float(fitted.iloc[position]),
            "residual": float(residual.iloc[position]),
        }
        if level is not None:
            row["level"] = float(level.iloc[position])
        if trend_component is not None:
            row["trend"] = float(trend_component.iloc[position])
        if season_component is not None:
            row["seasonal"] = float(season_component.iloc[position])
        fitted_rows.append(row)

    model_metrics: dict[str, Any] = {
        "method_family": HOLT_WINTERS_SPEC.family,
        "n_obs_used": n_obs,
        "n_obs_dropped": validated.n_obs_dropped,
        "frequency": validated.frequency,
        "raw_frequency": validated.raw_frequency,
        "seasonal_periods": periods,
        "trend": trend_norm,
        "seasonal": seasonal_norm,
        "sse": float(fit_result.sse),
        "aic": float(fit_result.aic),
        "aicc": float(fit_result.aicc),
        "bic": float(fit_result.bic),
        "tables": {"fitted_values": fitted_rows},
    }

    execution_log.append(
        "Lissage Holt-Winters ajusté "
        f"(trend={trend_norm}, seasonal={seasonal_norm}, "
        f"seasonal_periods={periods})."
    )

    generated_code = _generate_holt_winters_code(
        {
            "time": time,
            "value": value,
            "seasonal_periods": periods,
            "trend": trend_norm,
            "seasonal": seasonal_norm,
        }
    )

    return AnalysisResult(
        method=HOLT_WINTERS_SPEC.method_id,
        dataset_id="",
        variables={time: {"role": "time"}, value: {"role": "value"}},
        sample_size=n_obs,
        preprocessing=preprocessing,
        estimates=estimates,
        standard_errors={},
        confidence_intervals={},
        p_values={},
        model_metrics=model_metrics,
        diagnostics=diagnostics,
        warnings=[],
        assumptions_checked=list(HOLT_WINTERS_SPEC.assumptions),
        generated_code=generated_code,
        execution_log=execution_log,
        software_versions={
            "statsmodels": statsmodels.__version__,
            "pandas": pd.__version__,
        },
    )


register_method(STL_SPEC, run_stl_decomposition)
register_method(HOLT_WINTERS_SPEC, run_holt_winters)
register_codegen(STL_SPEC.method_id, _generate_stl_code)
register_codegen(HOLT_WINTERS_SPEC.method_id, _generate_holt_winters_code)
