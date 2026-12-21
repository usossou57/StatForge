"""Prévision et backtesting de séries temporelles (Phase 22 T22.7).

Ce module fournit :
- ``forecast_series`` : prévision hors échantillon à partir d'une série.
- ``run_backtest`` : validation par origine glissante (rolling origin), sans
  validation croisée aléatoire.

Métriques : MAE, RMSE, MAPE (avec garde-fou si zéros), MASE.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.errors import DependencyMissingError, InvalidMethodInputError
from app.results.codegen import register_codegen
from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, register_method
from app.timeseries.validation import validate_timeseries_inputs

FORECAST_SPEC = MethodSpec(
    method_id="forecast_series",
    label_fr="Prévision de série temporelle",
    family="timeseries",
    engine="python",
    outcome_types=["continuous"],
    predictor_types=[],
    min_sample_size=10,
    assumptions=[
        "Série indexée par une colonne datetime régulière",
        "Fréquence constante déclarée (D, W, M, Q ou Y)",
        "Modèle ajusté sur l'historique disponible uniquement",
    ],
    reference_impl="statsmodels / arch / app.timeseries",
    r_reference=None,
    phase=22,
    extra=None,
    default_params={"horizon": 12, "model": "arima"},
)

BACKTEST_SPEC = MethodSpec(
    method_id="backtest_series",
    label_fr="Backtesting de série temporelle (origine glissante)",
    family="timeseries",
    engine="python",
    outcome_types=["continuous"],
    predictor_types=[],
    min_sample_size=20,
    assumptions=[
        "Série indexée par une colonne datetime régulière",
        "Fréquence constante déclarée (D, W, M, Q ou Y)",
        "Origine glissante : aucun usage de données futures",
    ],
    reference_impl="app.timeseries.forecast",
    r_reference=None,
    phase=22,
    extra=None,
    default_params={"initial_window": 24, "horizon": 6, "step": 1, "model": "arima"},
)

SUPPORTED_BACKTEST_MODELS = {"arima", "holt_winters", "local_level_model"}


def _validate_positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise InvalidMethodInputError(
            f"Le paramètre '{name}' doit être un entier supérieur ou égal à 1."
        )
    integer = int(value)
    if integer < 1:
        raise InvalidMethodInputError(
            f"Le paramètre '{name}' doit être un entier supérieur ou égal à 1 "
            f"(reçu : {integer})."
        )
    return integer


def _mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(actual - predicted)))


def _rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def _mape(actual: np.ndarray, predicted: np.ndarray) -> float | None:
    """MAPE en pourcentage, avec garde-fou si des valeurs réelles sont nulles."""
    denom = np.abs(actual)
    if np.any(denom == 0):
        return None
    return float(np.mean(np.abs((actual - predicted) / denom)) * 100.0)


def _mase(actual: np.ndarray, predicted: np.ndarray, train: np.ndarray, seasonality: int = 1) -> float | None:
    """MASE : MAE du modèle / MAE du naïf saisonnier en échantillon."""
    errors = np.abs(actual - predicted)
    mae_model = float(np.mean(errors))
    seasonality = max(seasonality, 1)
    if train.size <= seasonality:
        return None
    naive_errors = np.abs(train[seasonality:] - train[:-seasonality])
    if naive_errors.size == 0:
        return None
    scale = float(np.mean(naive_errors))
    if scale == 0:
        return None
    return mae_model / scale


def _fit_and_forecast(
    train: pd.Series,
    horizon: int,
    model: str,
    model_params: dict[str, Any] | None = None,
) -> np.ndarray:
    """Ajuste un modèle simple sur ``train`` et prédit ``horizon`` pas."""
    params = model_params or {}
    if model == "arima":
        try:
            from statsmodels.tsa.arima.model import ARIMA
        except ImportError as exc:
            raise DependencyMissingError("statsmodels") from exc
        order = tuple(params.get("order", (1, 0, 0)))
        seasonal_order = tuple(params.get("seasonal_order", (0, 0, 0, 0)))
        fit = ARIMA(train, order=order, seasonal_order=seasonal_order).fit()
        forecast = fit.forecast(steps=horizon)
        return np.asarray(forecast, dtype=float)

    if model == "holt_winters":
        try:
            from statsmodels.tsa.holtwinters import ExponentialSmoothing
        except ImportError as exc:
            raise DependencyMissingError("statsmodels") from exc
        seasonal_periods = params.get("seasonal_periods")
        trend = params.get("trend", "add")
        seasonal = params.get("seasonal", None)
        if seasonal is not None and seasonal_periods is None:
            raise InvalidMethodInputError(
                "Le paramètre 'seasonal_periods' est requis lorsque 'seasonal' est activé."
            )
        fit = ExponentialSmoothing(
            train,
            trend=trend,
            seasonal=seasonal,
            seasonal_periods=seasonal_periods,
            initialization_method="estimated",
        ).fit(optimized=True)
        forecast = fit.forecast(horizon)
        return np.asarray(forecast, dtype=float)

    if model == "local_level_model":
        try:
            from statsmodels.tsa.statespace.structural import UnobservedComponents
        except ImportError as exc:
            raise DependencyMissingError("statsmodels") from exc
        fit = UnobservedComponents(train, level="local level").fit(disp=False)
        forecast = fit.get_forecast(steps=horizon).predicted_mean
        return np.asarray(forecast, dtype=float)

    raise InvalidMethodInputError(
        f"Modèle de prévision non supporté : {model!r}. "
        f"Valeurs autorisées : {', '.join(sorted(SUPPORTED_BACKTEST_MODELS))}."
    )


def _generate_forecast_code(params: dict[str, Any]) -> str:
    time = str(params.get("time", "date"))
    value = str(params.get("value", "value"))
    model = str(params.get("model", "arima"))
    horizon = int(params.get("horizon", 12))
    model_params = params.get("model_params") or {}
    return f'''import numpy as np
import pandas as pd

# 1. Chargement
df = pd.read_csv("donnees.csv")
df[{time!r}] = pd.to_datetime(df[{time!r}])
df = df.dropna(subset=[{time!r}, {value!r}]).sort_values({time!r})
series = pd.Series(df[{value!r}].to_numpy(dtype=float), index=pd.DatetimeIndex(df[{time!r}]))

# 2. Prévision (modèle refitté sur tout l'historique)
model_name = {model!r}
horizon = {horizon}
model_params = {model_params!r}
if model_name == "arima":
    from statsmodels.tsa.arima.model import ARIMA
    fit = ARIMA(series, order=tuple(model_params.get("order", (1,0,0))), seasonal_order=tuple(model_params.get("seasonal_order", (0,0,0,0)))).fit()
    pred = fit.forecast(steps=horizon)
elif model_name == "holt_winters":
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    fit = ExponentialSmoothing(series, trend=model_params.get("trend","add"), seasonal=model_params.get("seasonal"), seasonal_periods=model_params.get("seasonal_periods"), initialization_method="estimated").fit(optimized=True)
    pred = fit.forecast(horizon)
elif model_name == "local_level_model":
    from statsmodels.tsa.statespace.structural import UnobservedComponents
    fit = UnobservedComponents(series, level="local level").fit(disp=False)
    pred = fit.get_forecast(steps=horizon).predicted_mean
else:
    raise ValueError("Modèle non supporté")
print("Prévision générée.")
print(pred)
'''


def _generate_backtest_code(params: dict[str, Any]) -> str:
    time = str(params.get("time", "date"))
    value = str(params.get("value", "value"))
    model = str(params.get("model", "arima"))
    initial_window = int(params.get("initial_window", 24))
    horizon = int(params.get("horizon", 6))
    step = int(params.get("step", 1))
    model_params = params.get("model_params") or {}
    return f"""import numpy as np
import pandas as pd

# 1. Chargement
df = pd.read_csv("donnees.csv")
df[{time!r}] = pd.to_datetime(df[{time!r}])
df = df.dropna(subset=[{time!r}, {value!r}]).sort_values({time!r})
series = pd.Series(df[{value!r}].to_numpy(dtype=float), index=pd.DatetimeIndex(df[{time!r}]))

# 2. Backtesting par origine glissante (sans CV aléatoire)
model_name = {model!r}
initial_window = {initial_window}
horizon = {horizon}
step = {step}
model_params = {model_params!r}

def _fit_and_forecast(train, horizon, model_name, model_params):
    if model_name == "arima":
        from statsmodels.tsa.arima.model import ARIMA
        fit = ARIMA(train, order=tuple(model_params.get("order", (1,0,0))), seasonal_order=tuple(model_params.get("seasonal_order", (0,0,0,0)))).fit()
        return np.asarray(fit.forecast(steps=horizon), dtype=float)
    if model_name == "holt_winters":
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        fit = ExponentialSmoothing(train, trend=model_params.get("trend","add"), seasonal=model_params.get("seasonal"), seasonal_periods=model_params.get("seasonal_periods"), initialization_method="estimated").fit(optimized=True)
        return np.asarray(fit.forecast(horizon), dtype=float)
    if model_name == "local_level_model":
        from statsmodels.tsa.statespace.structural import UnobservedComponents
        fit = UnobservedComponents(train, level="local level").fit(disp=False)
        return np.asarray(fit.get_forecast(steps=horizon).predicted_mean, dtype=float)
    raise ValueError("Modèle non supporté")

rows = []
origin = initial_window
while origin + horizon <= len(series):
    train = series.iloc[:origin]
    test = series.iloc[origin:origin+horizon]
    pred = _fit_and_forecast(train, horizon, model_name, model_params)
    actual = test.to_numpy(dtype=float)
    for i in range(horizon):
        rows.append({{"origin": origin, "horizon": i+1, "actual": float(actual[i]), "predicted": float(pred[i])}})
    origin += step

mae = float(np.mean([abs(r["actual"]-r["predicted"]) for r in rows]))
rmse = float(np.sqrt(np.mean([(r["actual"]-r["predicted"])**2 for r in rows])))
print("Backtesting origine glissante terminé.")
print("n_folds=", len(set(r["origin"] for r in rows)), "MAE=", mae, "RMSE=", rmse)
"""


def forecast_series(
    result_ref: Any,
    horizon: int = 12,
) -> AnalysisResult:
    """Prévoit ``horizon`` pas futurs après réajustement sur l'historique.

    Signature spec T22.7 : ``forecast_series(result_ref, horizon)``.

    ``result_ref`` est un dictionnaire contenant au minimum :
    - ``df`` (DataFrame), ``time`` (colonne datetime), ``value`` (colonne cible)
    - ``model`` : ``"arima"``, ``"holt_winters"`` ou ``"local_level_model"``
    - ``model_params`` (optionnel) : paramètres du modèle

    Le modèle est réajusté sur l'historique complet (pas d'objet modèle stocké
    dans ``AnalysisResult``) pour produire une prévision déterministe.
    """
    if not isinstance(result_ref, dict):
        raise InvalidMethodInputError(
            "Le paramètre 'result_ref' doit être un dictionnaire contenant "
            "les clés 'df', 'time', 'value' et éventuellement 'model' / 'model_params'."
        )
    df = result_ref.get("df")
    time = result_ref.get("time")
    value = result_ref.get("value")
    model = result_ref.get("model", "arima")
    model_params = result_ref.get("model_params")

    if not isinstance(df, pd.DataFrame):
        raise InvalidMethodInputError("result_ref['df'] doit être un pandas DataFrame.")
    if not isinstance(time, str) or not time:
        raise InvalidMethodInputError("result_ref['time'] doit être une chaîne non vide.")
    if not isinstance(value, str) or not value:
        raise InvalidMethodInputError("result_ref['value'] doit être une chaîne non vide.")
    if not isinstance(model, str) or not model.strip():
        raise InvalidMethodInputError("Le paramètre 'model' doit être une chaîne non vide.")
    model_name = model.strip()
    if model_name not in SUPPORTED_BACKTEST_MODELS:
        raise InvalidMethodInputError(
            f"Modèle de prévision non supporté : {model_name!r}. "
            f"Valeurs autorisées : {', '.join(sorted(SUPPORTED_BACKTEST_MODELS))}."
        )
    horizon_validated = _validate_positive_int("horizon", horizon)

    validated = validate_timeseries_inputs(df, time, value)
    series = validated.series.astype(float)
    n_obs = len(series)
    if n_obs < FORECAST_SPEC.min_sample_size:
        raise InvalidMethodInputError(
            f"Observations insuffisantes : {n_obs} (minimum requis : {FORECAST_SPEC.min_sample_size})."
        )

    try:
        predicted = _fit_and_forecast(series, horizon_validated, model_name, model_params)
    except (ValueError, TypeError, np.linalg.LinAlgError, RuntimeError) as exc:
        raise InvalidMethodInputError(
            f"La prévision n'a pas pu être calculée : {exc}"
        ) from exc

    last_date = pd.Timestamp(series.index[-1])
    freq = validated.raw_frequency
    future_index = pd.date_range(start=last_date, periods=horizon_validated + 1, freq=freq)[1:]
    rows = [
        {"date": str(date), "horizon": i + 1, "forecast": float(predicted[i])}
        for i, date in enumerate(future_index)
    ]

    execution_log = [
        f"Série temporelle validée : {n_obs} observations, fréquence {validated.frequency}.",
        f"Modèle {model_name!r} réajusté sur l'historique complet puis prévision de {horizon_validated} pas.",
    ]

    return AnalysisResult(
        method=FORECAST_SPEC.method_id,
        dataset_id="",
        variables={time: {"role": "time"}, value: {"role": "value"}},
        sample_size=n_obs,
        preprocessing=list(validated.preprocessing),
        estimates={f"h_{i+1}": float(predicted[i]) for i in range(len(predicted))},
        standard_errors={},
        confidence_intervals={},
        p_values={},
        model_metrics={
            "method_family": FORECAST_SPEC.family,
            "model": model_name,
            "horizon": horizon_validated,
            "n_obs_used": n_obs,
            "frequency": validated.frequency,
            "raw_frequency": validated.raw_frequency,
            "model_params": model_params or {},
            "tables": {"forecast": rows},
        },
        diagnostics=[],
        warnings=[],
        assumptions_checked=list(FORECAST_SPEC.assumptions),
        generated_code=_generate_forecast_code(
            {"time": time, "value": value, "model": model_name, "horizon": horizon_validated, "model_params": model_params or {}}
        ),
        execution_log=execution_log,
        software_versions={"pandas": pd.__version__, "numpy": np.__version__},
    )


def run_backtest(
    df: pd.DataFrame,
    time: str,
    value: str,
    model: str,
    initial_window: int,
    horizon: int,
    step: int,
    model_params: dict[str, Any] | None = None,
) -> AnalysisResult:
    """Backtesting par origine glissante (rolling origin), sans fuite temporelle."""
    if not isinstance(model, str) or not model.strip():
        raise InvalidMethodInputError("Le paramètre 'model' doit être une chaîne non vide.")
    model_name = model.strip()
    if model_name not in SUPPORTED_BACKTEST_MODELS:
        raise InvalidMethodInputError(
            f"Modèle de prévision non supporté : {model_name!r}. "
            f"Valeurs autorisées : {', '.join(sorted(SUPPORTED_BACKTEST_MODELS))}."
        )
    initial_window_v = _validate_positive_int("initial_window", initial_window)
    horizon_v = _validate_positive_int("horizon", horizon)
    step_v = _validate_positive_int("step", step)

    validated = validate_timeseries_inputs(df, time, value)
    series = validated.series.astype(float)
    n_obs = len(series)
    min_required = initial_window_v + horizon_v
    if n_obs < min_required:
        raise InvalidMethodInputError(
            "Observations insuffisantes pour le backtesting : "
            f"{n_obs} observations disponibles, minimum requis "
            f"{min_required} (initial_window + horizon)."
        )

    folds: list[dict[str, Any]] = []
    all_actual: list[float] = []
    all_pred: list[float] = []
    fold_metrics: list[dict[str, Any]] = []

    origin = initial_window_v
    fold_index = 0
    while origin + horizon_v <= n_obs:
        train = series.iloc[:origin]
        test = series.iloc[origin:origin + horizon_v]
        try:
            pred = _fit_and_forecast(train, horizon_v, model_name, model_params)
        except (ValueError, TypeError, np.linalg.LinAlgError, RuntimeError) as exc:
            raise InvalidMethodInputError(
                f"Échec du backtesting au pli {fold_index + 1} (origine={origin}) : {exc}"
            ) from exc

        actual = np.asarray(test.to_numpy(dtype=float), dtype=float)
        pred = np.asarray(pred, dtype=float)
        if pred.shape[0] != actual.shape[0]:
            raise InvalidMethodInputError(
                "La prévision n'a pas retourné le bon nombre d'horizons."
            )

        mae = _mae(actual, pred)
        rmse = _rmse(actual, pred)
        mape = _mape(actual, pred)
        mase = _mase(actual, pred, np.asarray(train.to_numpy(dtype=float), dtype=float), seasonality=1)
        fold_metrics.append({"fold": fold_index + 1, "origin": origin, "mae": mae, "rmse": rmse, "mape": mape, "mase": mase})
        for i in range(horizon_v):
            folds.append({
                "fold": fold_index + 1,
                "origin": origin,
                "horizon": i + 1,
                "date": str(test.index[i]),
                "actual": float(actual[i]),
                "predicted": float(pred[i]),
                "error": float(actual[i] - pred[i]),
            })
        all_actual.extend(actual.tolist())
        all_pred.extend(pred.tolist())
        fold_index += 1
        origin += step_v

    if not fold_metrics:
        raise InvalidMethodInputError("Aucun pli de backtesting n'a pu être construit.")

    actual_all = np.asarray(all_actual, dtype=float)
    pred_all = np.asarray(all_pred, dtype=float)
    train_for_mase = np.asarray(series.iloc[:initial_window_v].to_numpy(dtype=float), dtype=float)
    aggregate = {
        "mae": _mae(actual_all, pred_all),
        "rmse": _rmse(actual_all, pred_all),
        "mape": _mape(actual_all, pred_all),
        "mase": _mase(actual_all, pred_all, train_for_mase, seasonality=1),
        "n_folds": len(fold_metrics),
        "n_predictions": int(actual_all.size),
    }

    execution_log = [
        f"Série temporelle validée : {n_obs} observations, fréquence {validated.frequency}.",
        (
            "Backtesting origine glissante (sans CV aléatoire) : "
            f"model={model_name!r}, initial_window={initial_window_v}, horizon={horizon_v}, step={step_v}, "
            f"n_folds={aggregate['n_folds']}."
        ),
        "Métriques calculées : MAE, RMSE, MAPE (None si valeurs réelles nulles), MASE (naïf lag-1).",
    ]

    return AnalysisResult(
        method=BACKTEST_SPEC.method_id,
        dataset_id="",
        variables={time: {"role": "time"}, value: {"role": "value"}},
        sample_size=n_obs,
        preprocessing=list(validated.preprocessing),
        estimates={k: float(v) for k, v in aggregate.items() if isinstance(v, (int, float)) and v is not None},
        standard_errors={},
        confidence_intervals={},
        p_values={},
        model_metrics={
            "method_family": BACKTEST_SPEC.family,
            "model": model_name,
            "initial_window": initial_window_v,
            "horizon": horizon_v,
            "step": step_v,
            "n_obs_used": n_obs,
            "frequency": validated.frequency,
            "raw_frequency": validated.raw_frequency,
            "model_params": model_params or {},
            "aggregate_metrics": aggregate,
            "fold_metrics": fold_metrics,
            "tables": {"backtest_folds": folds},
        },
        diagnostics=[],
        warnings=[],
        assumptions_checked=list(BACKTEST_SPEC.assumptions),
        generated_code=_generate_backtest_code(
            {"time": time, "value": value, "model": model_name, "initial_window": initial_window_v, "horizon": horizon_v, "step": step_v, "model_params": model_params or {}}
        ),
        execution_log=execution_log,
        software_versions={"pandas": pd.__version__, "numpy": np.__version__},
    )


register_method(FORECAST_SPEC, forecast_series)
register_codegen(FORECAST_SPEC.method_id, _generate_forecast_code)
register_method(BACKTEST_SPEC, run_backtest)

# Alias ID aligné nom d'outil (dette registre)
try:
    from dataclasses import replace as _dc_replace
    register_method(_dc_replace(BACKTEST_SPEC, method_id="backtest"), run_backtest)
except Exception:  # noqa: BLE001, S110
    pass
register_codegen(BACKTEST_SPEC.method_id, _generate_backtest_code)
