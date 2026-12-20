"""Modélisation ARIMA, SARIMA et SARIMAX (Phase 22 T22.3).

Le module expose ``run_arima`` enregistré dans le registre central des
méthodes et dans le registre de génération de code. La convention temporelle
de la Phase 22 est appliquée via ``validate_multivariate_timeseries`` :
colonne ``datetime`` régulière (``D``, ``W``, ``M``, ``Q`` ou ``Y``), valeurs
manquantes internes rejetées, valeurs manquantes en début/fin rognées.

Lorsque ``order`` est ``None``, l'ordre ``(p, d, q)`` est sélectionné par
minimisation de l'AIC sur une grille bornée (``p <= 3``, ``d <= 2``,
``q <= 3``, soit 48 candidats) consignée dans ``execution_log``. Les
diagnostics portent sur la convergence de l'optimiseur et sur
l'autocorrélation des résidus standardisés par le test de Ljung-Box
(``AUTOCORRELATED_RESIDUALS``).
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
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
from app.timeseries.validation import validate_multivariate_timeseries

ARIMA_SPEC = MethodSpec(
    method_id="arima",
    label_fr="Modèle ARIMA / SARIMA / SARIMAX",
    family="timeseries",
    engine="python",
    outcome_types=["continuous"],
    predictor_types=["continuous"],
    min_sample_size=10,
    assumptions=[
        "Série indexée par une colonne datetime régulière",
        "Fréquence constante déclarée (D, W, M, Q ou Y)",
        "Stationnarité obtenue par différenciation(s) d et D",
        "Résidus standardisés sans autocorrélation (Ljung-Box)",
    ],
    reference_impl="statsmodels.tsa.arima.model.ARIMA",
    r_reference="forecast::Arima",
    phase=22,
    extra=None,
    default_params={
        "order": None,
        "seasonal_order": None,
        "exog": None,
    },
)

# Bornes de la recherche d'ordre par AIC (V2 T22.3).
GRID_MAX_AR = 3
GRID_MAX_DIFF = 2
GRID_MAX_MA = 3

# Ljung-Box : règle usuelle sur le nombre de décalages (min(10, n/5)).
LJUNG_BOX_MAX_LAGS = 10


# ============================================================================
# Validation des paramètres
# ============================================================================


def _validate_order(value: Any) -> tuple[int, int, int]:
    """Valide un ordre ARIMA ``(p, d, q)`` d'entiers non négatifs."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise InvalidMethodInputError(
            "Le paramètre 'order' doit être None ou un triplet d'entiers "
            "(p, d, q)."
        )
    if len(value) != 3:
        raise InvalidMethodInputError(
            "Le paramètre 'order' doit contenir exactement trois entiers "
            "(p, d, q)."
        )
    validated: list[int] = []
    for component in value:
        if isinstance(component, bool) or not isinstance(
            component, (int, np.integer)
        ):
            raise InvalidMethodInputError(
                "Le paramètre 'order' doit contenir des entiers supérieurs "
                "ou égaux à 0."
            )
        integer = int(component)
        if integer < 0:
            raise InvalidMethodInputError(
                "Le paramètre 'order' doit contenir des entiers supérieurs "
                f"ou égaux à 0 (reçu : {integer})."
            )
        validated.append(integer)
    return validated[0], validated[1], validated[2]


def _validate_seasonal_order(
    value: Any,
) -> tuple[int, int, int, int] | None:
    """Valide un ordre saisonnier ``(P, D, Q, s)`` ou ``None``."""
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise InvalidMethodInputError(
            "Le paramètre 'seasonal_order' doit être None ou un quadruplet "
            "d'entiers (P, D, Q, s)."
        )
    if len(value) != 4:
        raise InvalidMethodInputError(
            "Le paramètre 'seasonal_order' doit contenir exactement quatre "
            "entiers (P, D, Q, s)."
        )
    validated: list[int] = []
    for component in value:
        if isinstance(component, bool) or not isinstance(
            component, (int, np.integer)
        ):
            raise InvalidMethodInputError(
                "Le paramètre 'seasonal_order' doit contenir des entiers "
                "supérieurs ou égaux à 0."
            )
        integer = int(component)
        if integer < 0:
            raise InvalidMethodInputError(
                "Le paramètre 'seasonal_order' doit contenir des entiers "
                f"supérieurs ou égaux à 0 (reçu : {integer})."
            )
        validated.append(integer)
    p_seasonal, d_seasonal, q_seasonal, period = validated
    if p_seasonal == 0 and d_seasonal == 0 and q_seasonal == 0 and period == 0:
        return None
    if period == 0:
        raise InvalidMethodInputError(
            "La période saisonnière 's' doit être supérieure ou égale à 2 "
            "lorsque des composantes saisonnières sont demandées."
        )
    if period < 2:
        raise InvalidMethodInputError(
            "La période saisonnière 's' doit être un entier supérieur ou "
            f"égal à 2 (reçu : {period})."
        )
    return p_seasonal, d_seasonal, q_seasonal, period


def _validate_exog(exog: Any, value: str) -> list[str]:
    """Valide la liste des colonnes exogènes."""
    if exog is None:
        return []
    if isinstance(exog, (str, bytes)) or not isinstance(exog, Sequence):
        raise InvalidMethodInputError(
            "Le paramètre 'exog' doit être None ou une liste de noms de "
            "colonnes exogènes."
        )
    columns = list(exog)
    if not columns:
        return []
    for column in columns:
        if not isinstance(column, str) or not column.strip():
            raise InvalidMethodInputError(
                "Le paramètre 'exog' doit contenir des noms de colonnes "
                "non vides."
            )
    if len(set(columns)) != len(columns):
        raise InvalidMethodInputError(
            "Les colonnes exogènes doivent être distinctes."
        )
    if value in columns:
        raise InvalidMethodInputError(
            f"La colonne exogène '{value}' ne peut pas être la série modélisée."
        )
    return columns


def _ensure_non_constant(frame: pd.DataFrame, value: str) -> None:
    """Rejette une série constante, non identifiable en ARIMA."""
    if frame[value].nunique(dropna=False) <= 1:
        raise InvalidMethodInputError(
            f"La série '{value}' est constante : le modèle ARIMA n'est pas "
            "identifiable."
        )


# ============================================================================
# Ajustement et diagnostics
# ============================================================================


def _is_converged(fit_result: Any) -> bool | None:
    """Retourne l'état de convergence de l'optimiseur statsmodels."""
    mle_retvals = getattr(fit_result, "mle_retvals", None)
    if isinstance(mle_retvals, dict):
        converged = mle_retvals.get("converged", mle_retvals.get("success"))
        if converged is None:
            return None
        return bool(converged)
    if mle_retvals is not None:
        converged = getattr(
            mle_retvals, "success", getattr(mle_retvals, "converged", None)
        )
        if converged is None:
            return None
        return bool(converged)
    return None


def _fit_arima_with_warnings(
    endog: pd.Series,
    exog: pd.DataFrame | None,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int] | None,
    trend: str,
) -> tuple[Any, list[str], list[str]]:
    """Ajuste un ARIMA et capture les avertissements statsmodels.

    Returns:
        ``(fit_result, convergence_messages, other_messages)``.
    """
    from statsmodels.tools.sm_exceptions import (
        ConvergenceWarning,
        EstimationWarning,
    )
    from statsmodels.tsa.arima.model import ARIMA

    seasonal_tuple = seasonal_order or (0, 0, 0, 0)
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        model = ARIMA(
            endog,
            exog=exog,
            order=order,
            seasonal_order=seasonal_tuple,
            trend=trend,
        )
        fit_result = model.fit()

    convergence_messages: list[str] = []
    other_messages: list[str] = []
    for record in records:
        message = str(record.message)
        if issubclass(record.category, ConvergenceWarning):
            convergence_messages.append(message)
        elif issubclass(record.category, EstimationWarning):
            other_messages.append(message)
    return fit_result, convergence_messages, other_messages


def _unique_messages(messages: Sequence[str]) -> list[str]:
    """Dédoublonne des messages en conservant leur ordre d'apparition."""
    seen: set[str] = set()
    unique: list[str] = []
    for message in messages:
        if message not in seen:
            seen.add(message)
            unique.append(message)
    return unique


def _finite_or_none(value: Any) -> float | None:
    """Convertit une métrique en float fini ou retourne ``None``."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _extract_parameters(
    fit_result: Any,
) -> tuple[
    dict[str, float],
    dict[str, float],
    dict[str, float],
    dict[str, tuple[float, float]],
    list[str],
]:
    """Extrait coefficients, erreurs standard, p-values et intervalles."""
    names = list(getattr(fit_result, "param_names", None) or [])
    if not names:
        names = list(getattr(getattr(fit_result, "model", None), "param_names", []))
    params = np.asarray(fit_result.params, dtype=float).ravel()
    bse = np.asarray(fit_result.bse, dtype=float).ravel()
    pvalues = np.asarray(fit_result.pvalues, dtype=float).ravel()
    conf_int = np.asarray(fit_result.conf_int(), dtype=float)
    if conf_int.ndim == 1 and conf_int.size == params.size * 2:
        conf_int = conf_int.reshape(params.size, 2)

    estimates: dict[str, float] = {}
    standard_errors: dict[str, float] = {}
    p_values_dict: dict[str, float] = {}
    confidence_intervals: dict[str, tuple[float, float]] = {}
    omitted: list[str] = []

    for index in range(params.size):
        name = names[index] if index < len(names) else f"param_{index}"
        if math.isfinite(float(params[index])):
            estimates[name] = float(params[index])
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
    return (
        estimates,
        standard_errors,
        p_values_dict,
        confidence_intervals,
        omitted,
    )


def _compute_ljung_box(
    fit_result: Any,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int] | None,
    n_obs: int,
) -> dict[str, Any]:
    """Calcule le test de Ljung-Box sur les résidus standardisés.

    Le nombre de décalages suit la règle usuelle ``min(10, n // 5)`` ; les
    degrés de liberté ajustés comptent les paramètres AR/MA non saisonniers
    et saisonniers (``p + q + P + Q``, hors constante et variance), convention
    compatible avec ``stats::Box.test(fitdf = ...)``.
    """
    from statsmodels.stats.diagnostic import acorr_ljungbox

    standardized = np.asarray(
        fit_result.standardized_forecasts_error, dtype=float
    ).ravel()
    if standardized.size == 0 or not np.isfinite(standardized).all():
        raise InvalidMethodInputError(
            "Les résidus standardisés du modèle ARIMA sont vides ou non "
            "finis : le diagnostic de Ljung-Box ne peut pas être calculé."
        )

    p_seasonal = seasonal_order[0] if seasonal_order else 0
    q_seasonal = seasonal_order[2] if seasonal_order else 0
    model_df = order[0] + order[2] + p_seasonal + q_seasonal

    lags = min(LJUNG_BOX_MAX_LAGS, max(1, n_obs // 5))
    if lags <= model_df:
        lags = model_df + 1
    if lags > standardized.size - 1:
        raise InvalidMethodInputError(
            "Observations insuffisantes pour le diagnostic de Ljung-Box : "
            f"{int(standardized.size)} résidus pour {lags} décalages requis "
            f"(paramètres AR/MA ajustés : {model_df}). Simplifiez l'ordre du "
            "modèle ou fournissez davantage d'observations."
        )

    table = acorr_ljungbox(
        standardized,
        lags=[lags],
        model_df=model_df,
        return_df=True,
    )
    statistic = float(table["lb_stat"].iloc[0])
    p_value = float(table["lb_pvalue"].iloc[0])
    return {
        "statistic": statistic,
        "p_value": p_value,
        "lags": int(lags),
        "model_df": int(model_df),
        "alpha": TIME_SERIES_ALPHA,
    }


# ============================================================================
# Recherche d'ordre par AIC
# ============================================================================


def _select_order_by_aic(
    endog: pd.Series,
    exog: pd.DataFrame | None,
    seasonal_order: tuple[int, int, int, int] | None,
    execution_log: list[str],
) -> tuple[tuple[int, int, int], list[dict[str, Any]], dict[str, Any]]:
    """Sélectionne l'ordre par AIC sur la grille bornée de la spécification."""
    candidates = [
        (p, d, q)
        for p in range(GRID_MAX_AR + 1)
        for d in range(GRID_MAX_DIFF + 1)
        for q in range(GRID_MAX_MA + 1)
    ]
    execution_log.append(
        "Recherche d'ordre ARIMA par AIC sur grille bornée : "
        f"p dans [0, {GRID_MAX_AR}], d dans [0, {GRID_MAX_DIFF}], "
        f"q dans [0, {GRID_MAX_MA}] ({len(candidates)} candidats ; "
        "ordre saisonnier maintenu fixe)."
    )

    rows: list[dict[str, Any]] = []
    best_order: tuple[int, int, int] | None = None
    best_aic: float | None = None
    n_failures = 0
    n_non_converged = 0

    for p, d, q in candidates:
        candidate = (p, d, q)
        trend = "c" if d == 0 else "n"
        row: dict[str, Any] = {
            "p": p,
            "d": d,
            "q": q,
            "aic": None,
            "converged": False,
            "status": "echec",
            "selected": False,
        }
        try:
            fit_result, convergence_messages, _ = _fit_arima_with_warnings(
                endog=endog,
                exog=exog,
                order=candidate,
                seasonal_order=seasonal_order,
                trend=trend,
            )
        except (
            ValueError,
            TypeError,
            np.linalg.LinAlgError,
            ZeroDivisionError,
        ) as exc:
            # Certains candidats de la grille échouent (ordre non identifiable,
            # matrices singulières, période saisonnière trop longue...).
            n_failures += 1
            reason = f"{type(exc).__name__}: {exc}"
            row["error"] = reason[:200]
            rows.append(row)
            execution_log.append(
                f"Recherche AIC | (p={p}, d={d}, q={q}) : échec ({reason[:120]})."
            )
            continue

        converged = _is_converged(fit_result)
        aic = _finite_or_none(getattr(fit_result, "aic", None))
        row["converged"] = bool(converged) if converged is not None else False
        if (
            converged is False
            or convergence_messages
            or aic is None
        ):
            n_non_converged += 1
            row["status"] = "non_converge"
            reason = (
                "; ".join(convergence_messages)[:160]
                if convergence_messages
                else "optimisation non convergée ou AIC non fini"
            )
            row["error"] = reason
            if aic is not None:
                row["aic"] = aic
            rows.append(row)
            execution_log.append(
                f"Recherche AIC | (p={p}, d={d}, q={q}) : non retenu "
                f"({reason})."
            )
            continue

        row["aic"] = aic
        row["status"] = "ok"
        rows.append(row)
        execution_log.append(
            f"Recherche AIC | (p={p}, d={d}, q={q}) : AIC={aic:.6f}."
        )

        if best_aic is None or aic < best_aic:
            best_aic = aic
            best_order = candidate

    if best_order is None or best_aic is None:
        raise InvalidMethodInputError(
            "Aucun modèle ARIMA de la grille bornée par AIC n'a pu être "
            "estimé de façon convergée. Vérifiez la série ou fournissez un "
            "ordre explicite."
        )

    for row in rows:
        if (
            int(row["p"]) == best_order[0]
            and int(row["d"]) == best_order[1]
            and int(row["q"]) == best_order[2]
            and row["status"] == "ok"
        ):
            row["selected"] = True
            break

    execution_log.append(
        "Ordre retenu par AIC : "
        f"(p={best_order[0]}, d={best_order[1]}, q={best_order[2]}) "
        f"avec AIC={best_aic:.6f} "
        f"({len(candidates)} candidats évalués, {n_failures} échecs, "
        f"{n_non_converged} non convergés)."
    )
    selection = {
        "criterion": "aic",
        "bounds": {
            "p": [0, GRID_MAX_AR],
            "d": [0, GRID_MAX_DIFF],
            "q": [0, GRID_MAX_MA],
        },
        "n_candidates": len(candidates),
        "n_failures": n_failures,
        "n_non_converged": n_non_converged,
        "selected_order": list(best_order),
        "selected_aic": best_aic,
    }
    return best_order, rows, selection


# ============================================================================
# Génération de code reproductible
# ============================================================================


def _generate_arima_code(params: dict[str, Any]) -> str:
    """Génère un script Python autonome pour un modèle ARIMA ajusté."""
    time = str(params.get("time", "date"))
    value = str(params.get("value", "value"))
    order_raw = params.get("order")
    if order_raw is None:
        raise ValueError(
            "L'ordre ARIMA doit être fourni au générateur de code "
            "(ordre sélectionné ou explicite)."
        )
    order = _validate_order(order_raw)
    seasonal_order = _validate_seasonal_order(params.get("seasonal_order"))
    exog_columns = _validate_exog(params.get("exog"), value)
    selected_auto = bool(params.get("order_selected_by_aic", False))
    trend = "c" if order[1] == 0 else "n"

    columns = [time, value, *exog_columns]
    subset_literal = repr(columns)
    if exog_columns:
        exog_block = (
            f"exog = df[{exog_columns!r}].to_numpy(dtype=float)\n"
        )
    else:
        exog_block = "exog = None\n"

    automatic_comment = (
        "# Ordre sélectionné par recherche AIC bornée "
        "(p, q <= 3 ; d <= 2).\n"
        if selected_auto
        else ""
    )
    seasonal_tuple = seasonal_order or (0, 0, 0, 0)
    p_seasonal = seasonal_tuple[0]
    q_seasonal = seasonal_tuple[2]
    model_df = order[0] + order[2] + p_seasonal + q_seasonal
    # Le nombre de décalages dépend de la taille effective de l'échantillon,
    # inconnue avant exécution du script : on reproduit la règle usuelle.
    return f'''import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.arima.model import ARIMA

# 1. Chargement et mise en forme de la série
df = pd.read_csv("donnees.csv")
df["{time}"] = pd.to_datetime(df["{time}"])
columns = {subset_literal}
df = df.dropna(subset=columns).sort_values("{time}")
index = pd.DatetimeIndex(df["{time}"])
inferred = pd.infer_freq(index)
if inferred is not None:
    index = pd.DatetimeIndex(index, freq=inferred)
endog = pd.Series(df["{value}"].to_numpy(dtype=float), index=index)
{exog_block}
# 2. Ajustement du modèle ARIMA
{automatic_comment}fit = ARIMA(
    endog,
    exog=exog,
    order={order!r},
    seasonal_order={seasonal_tuple!r},
    trend={trend!r},
).fit()
print("Modèle ARIMA ajusté.")
print("Paramètres estimés :", dict(zip(fit.param_names, fit.params)))
print(
    f"AIC = {{fit.aic:.6f}}, BIC = {{fit.bic:.6f}}, "
    f"log-vraisemblance = {{fit.llf:.6f}}"
)

# 3. Diagnostic de Ljung-Box des résidus standardisés
residuals = np.asarray(fit.standardized_forecasts_error, dtype=float).ravel()
n_obs = len(residuals)
lags = min({LJUNG_BOX_MAX_LAGS}, max(1, n_obs // 5))
model_df = {model_df}
if lags <= model_df:
    lags = model_df + 1
ljung_box = acorr_ljungbox(
    residuals,
    lags=[lags],
    model_df=model_df,
    return_df=True,
)
print("Ljung-Box :", ljung_box.to_dict("records"))
'''


# ============================================================================
# Point d'entrée public
# ============================================================================


def run_arima(
    df: pd.DataFrame,
    time: str,
    value: str,
    order: Sequence[int] | None = None,
    seasonal_order: Sequence[int] | None = None,
    exog: Sequence[str] | None = None,
) -> AnalysisResult:
    """Ajuste un modèle ARIMA, SARIMA ou SARIMAX sur une série temporelle.

    Args:
        df: DataFrame contenant les données.
        time: Nom de la colonne temporelle (datetime régulier).
        value: Nom de la colonne numérique de la série à modéliser.
        order: Ordre ``(p, d, q)``. Si ``None``, recherche par AIC sur la
            grille bornée ``p <= 3``, ``d <= 2``, ``q <= 3``, consignée dans
            ``execution_log``.
        seasonal_order: Ordre saisonnier ``(P, D, Q, s)`` ou ``None``.
        exog: Noms des colonnes exogènes (SARIMAX) ou ``None``.

    Returns:
        ``AnalysisResult`` contenant les coefficients estimés, leurs
        erreurs standard, p-values et intervalles de confiance, les critères
        d'information, le résultat de Ljung-Box dans
        ``model_metrics["ljung_box"]`` et les diagnostics associés
        (``NONCONVERGENCE``, ``AUTOCORRELATED_RESIDUALS``).

    Raises:
        DependencyMissingError: Si statsmodels n'est pas installé.
        InvalidMethodInputError: Si la convention temporelle, les paramètres
            ou l'échantillon ne sont pas valides.
    """
    try:
        import statsmodels
    except ImportError as exc:
        raise DependencyMissingError("statsmodels") from exc

    order_validated = _validate_order(order) if order is not None else None
    seasonal_validated = _validate_seasonal_order(seasonal_order)
    exog_columns = _validate_exog(exog, value)

    variables = [value, *exog_columns]
    validated = validate_multivariate_timeseries(df, time, variables)
    frame = validated.frame
    n_obs = len(frame)
    if n_obs < ARIMA_SPEC.min_sample_size:
        raise InvalidMethodInputError(
            f"Observations insuffisantes : {n_obs} "
            f"(minimum requis : {ARIMA_SPEC.min_sample_size})."
        )
    _ensure_non_constant(frame, value)

    endog = pd.Series(
        frame[value].to_numpy(dtype=float),
        index=pd.DatetimeIndex(frame.index),
        name=value,
    )
    exog_frame: pd.DataFrame | None = None
    if exog_columns:
        exog_frame = pd.DataFrame(
            frame[exog_columns].to_numpy(dtype=float),
            index=endog.index,
            columns=exog_columns,
        )

    preprocessing = list(validated.preprocessing)
    execution_log = [
        (
            f"Série temporelle validée : {n_obs} observations, "
            f"fréquence {validated.frequency}."
        ),
    ]

    order_selection: dict[str, Any] | None = None
    grid_rows: list[dict[str, Any]] = []
    if order_validated is None:
        order_validated, grid_rows, order_selection = _select_order_by_aic(
            endog=endog,
            exog=exog_frame,
            seasonal_order=seasonal_validated,
            execution_log=execution_log,
        )
        order_selected_by_aic = True
        order_origin = "recherche_aic"
    else:
        order_selected_by_aic = False
        order_origin = "explicite"

    trend = "c" if order_validated[1] == 0 else "n"
    try:
        fit_result, convergence_messages, other_messages = (
            _fit_arima_with_warnings(
                endog=endog,
                exog=exog_frame,
                order=order_validated,
                seasonal_order=seasonal_validated,
                trend=trend,
            )
        )
    except (ValueError, TypeError, np.linalg.LinAlgError) as exc:
        raise InvalidMethodInputError(
            "Le modèle ARIMA n'a pas pu être estimé avec ces paramètres : "
            f"{exc}"
        ) from exc

    (
        estimates,
        standard_errors,
        p_values,
        confidence_intervals,
        omitted_parameters,
    ) = _extract_parameters(fit_result)

    warnings_list = _unique_messages(
        [*convergence_messages, *other_messages]
    )
    if omitted_parameters:
        warnings_list.append(
            "Paramètres non finis exclus des résultats : "
            + ", ".join(omitted_parameters)
            + "."
        )

    diagnostics = check_arima_convergence(
        fit_result,
        optimization_warnings=convergence_messages,
    )

    ljung_box = _compute_ljung_box(
        fit_result=fit_result,
        order=order_validated,
        seasonal_order=seasonal_validated,
        n_obs=n_obs,
    )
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

    aic = _finite_or_none(getattr(fit_result, "aic", None))
    aicc_raw = getattr(fit_result, "aicc", None)
    if aicc_raw is None:
        try:
            aicc_raw = float(fit_result.aic) + (
                2.0
                * (len(estimates) + 1)
                * (len(estimates) + 2)
                / max(1, n_obs - len(estimates) - 2)
            )
        except (TypeError, ValueError):
            aicc_raw = None
    bic = _finite_or_none(getattr(fit_result, "bic", None))
    log_likelihood = _finite_or_none(getattr(fit_result, "llf", None))
    hqic = _finite_or_none(getattr(fit_result, "hqic", None))

    execution_log.append(
        "Modèle ARIMA ajusté "
        f"(order={order_validated}, "
        f"seasonal_order={seasonal_validated}, trend={trend}, "
        f"exog={exog_columns or None}) : "
        f"n_obs={n_obs}, AIC={aic if aic is not None else 'non fini'}."
    )
    execution_log.append(
        "Diagnostic de Ljung-Box des résidus standardisés : "
        f"Q={ljung_box['statistic']:.6f}, "
        f"p-value={ljung_box['p_value']:.6f}, "
        f"lags={ljung_box['lags']}, model_df={ljung_box['model_df']}."
    )

    model_metrics: dict[str, Any] = {
        "method_family": ARIMA_SPEC.family,
        "order": list(order_validated),
        "seasonal_order": (
            list(seasonal_validated) if seasonal_validated else None
        ),
        "trend": trend,
        "exog": list(exog_columns),
        "order_origin": order_origin,
        "n_obs_used": n_obs,
        "n_obs_dropped": validated.n_obs_dropped,
        "frequency": validated.frequency,
        "raw_frequency": validated.raw_frequency,
        "aic": aic,
        "aicc": _finite_or_none(aicc_raw),
        "bic": bic,
        "hqic": hqic,
        "log_likelihood": log_likelihood,
        "ljung_box": ljung_box,
        "tables": {},
    }
    if order_selection is not None:
        model_metrics["order_selection"] = order_selection
        model_metrics["tables"]["aic_grid_search"] = grid_rows

    variables_meta: dict[str, Any] = {
        time: {"role": "time"},
        value: {"role": "value"},
    }
    for column in exog_columns:
        variables_meta[column] = {"role": "exog"}

    generated_code = _generate_arima_code(
        {
            "time": time,
            "value": value,
            "order": list(order_validated),
            "seasonal_order": (
                list(seasonal_validated) if seasonal_validated else None
            ),
            "exog": list(exog_columns),
            "order_selected_by_aic": order_selected_by_aic,
        }
    )

    return AnalysisResult(
        method=ARIMA_SPEC.method_id,
        dataset_id="",
        variables=variables_meta,
        sample_size=n_obs,
        preprocessing=preprocessing,
        estimates=estimates,
        standard_errors=standard_errors,
        confidence_intervals=confidence_intervals,
        p_values=p_values,
        model_metrics=model_metrics,
        diagnostics=diagnostics,
        warnings=warnings_list,
        assumptions_checked=list(ARIMA_SPEC.assumptions),
        generated_code=generated_code,
        execution_log=execution_log,
        software_versions={
            "statsmodels": statsmodels.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    )


register_method(ARIMA_SPEC, run_arima)
register_codegen(ARIMA_SPEC.method_id, _generate_arima_code)
