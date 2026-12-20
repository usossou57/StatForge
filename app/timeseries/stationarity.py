"""Stationnarité, cointégration et causalité de Granger (Phase 22 T22.2).

Ce module expose quatre méthodes déterministes enregistrées dans le registre
central :

* ``run_adf_test`` : test de racine unitaire d'Augmented Dickey-Fuller ;
* ``run_kpss_test`` : test de stationnarité de Kwiatkowski-Phillips-Schmidt-Shin ;
* ``run_cointegration_test`` : test d'Engle-Granger ou de Johansen ;
* ``run_granger_causality`` : test de causalité de Granger.

La convention temporelle de la Phase 22 est appliquée via
``validate_timeseries_inputs`` / ``validate_multivariate_timeseries`` : colonne
``datetime`` régulière (``D``, ``W``, ``M``, ``Q``, ``Y``), valeurs manquantes
internes rejetées, valeurs manquantes en début/fin rognées explicitement.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from app.diagnostics.checks_timeseries import (
    check_cointegration,
    check_stationarity,
)
from app.errors import DependencyMissingError, InvalidMethodInputError
from app.results.codegen import register_codegen
from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, register_method
from app.timeseries.validation import (
    validate_multivariate_timeseries,
    validate_timeseries_inputs,
)

SD_ALPHA = 0.05

ADF_SPEC = MethodSpec(
    method_id="adf_test",
    label_fr="Test de racine unitaire d'Augmented Dickey-Fuller",
    family="timeseries",
    engine="python",
    outcome_types=["continuous"],
    predictor_types=[],
    min_sample_size=10,
    assumptions=[
        "Série indexée par une colonne datetime régulière",
        "Fréquence constante déclarée (D, W, M, Q ou Y)",
        "Spécification déterministe (constante et/ou tendance) adaptée au processus",
    ],
    reference_impl="statsmodels.tsa.stattools.adfuller",
    r_reference="tseries::adf.test",
    phase=22,
    extra=None,
    default_params={"regression": "c", "maxlag": None, "autolag": "AIC"},
)

KPSS_SPEC = MethodSpec(
    method_id="kpss_test",
    label_fr="Test de stationnarité KPSS",
    family="timeseries",
    engine="python",
    outcome_types=["continuous"],
    predictor_types=[],
    min_sample_size=10,
    assumptions=[
        "Série indexée par une colonne datetime régulière",
        "Fréquence constante déclarée (D, W, M, Q ou Y)",
        "Hypothèse nulle de stationnarité au niveau ou autour d'une tendance",
    ],
    reference_impl="statsmodels.tsa.stattools.kpss",
    r_reference="tseries::kpss.test",
    phase=22,
    extra=None,
    default_params={"regression": "c", "nlags": "auto"},
)

COINTEGRATION_SPEC = MethodSpec(
    method_id="cointegration_test",
    label_fr="Test de cointégration (Engle-Granger / Johansen)",
    family="timeseries",
    engine="python",
    outcome_types=["continuous"],
    predictor_types=["continuous"],
    min_sample_size=10,
    assumptions=[
        "Séries indexées par une colonne datetime régulière commune",
        "Fréquence constante déclarée (D, W, M, Q ou Y)",
        "Séries intégrées d'ordre 1 (pour Engle-Granger bivarié)",
    ],
    reference_impl=(
        "statsmodels.tsa.stattools.coint / "
        "statsmodels.tsa.vector_ar.vecm.coint_johansen"
    ),
    r_reference="urca::ca.jo",
    phase=22,
    extra=None,
    default_params={"method": "auto", "trend": "c", "autolag": "aic"},
)

GRANGER_SPEC = MethodSpec(
    method_id="granger_causality",
    label_fr="Test de causalité de Granger",
    family="timeseries",
    engine="python",
    outcome_types=["continuous"],
    predictor_types=["continuous"],
    min_sample_size=10,
    assumptions=[
        "Séries indexées par une colonne datetime régulière commune",
        "Fréquence constante déclarée (D, W, M, Q ou Y)",
        "Séries stationnaires ou correctement différenciées",
    ],
    reference_impl="statsmodels.tsa.stattools.grangercausalitytests",
    r_reference="lmtest::grangertest",
    phase=22,
    extra=None,
    default_params={"max_lag": 1},
)


# ============================================================================
# Validation des paramètres
# ============================================================================


def _validate_optional_lag(value: Any, name: str) -> int | None:
    """Valide un décalage maximal optionnel (entier >= 0 ou None)."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise InvalidMethodInputError(
            f"Le paramètre '{name}' doit être un entier supérieur ou égal à 0 "
            "ou None."
        )
    lag = int(value)
    if lag < 0:
        raise InvalidMethodInputError(
            f"Le paramètre '{name}' doit être supérieur ou égal à 0 "
            f"(valeur reçue : {lag})."
        )
    return lag


def _validate_positive_lag(value: Any, name: str) -> int:
    """Valide un décalage maximal strictement positif."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise InvalidMethodInputError(
            f"Le paramètre '{name}' doit être un entier supérieur ou égal à 1."
        )
    lag = int(value)
    if lag < 1:
        raise InvalidMethodInputError(
            f"Le paramètre '{name}' doit être supérieur ou égal à 1 "
            f"(valeur reçue : {lag})."
        )
    return lag


def _validate_adf_regression(regression: str) -> str:
    """Valide la spécification déterministe du test ADF."""
    if not isinstance(regression, str):
        raise InvalidMethodInputError(
            "Le paramètre 'regression' doit être une chaîne ('c', 'ct', 'ctt' "
            "ou 'n')."
        )
    normalized = regression.strip().lower()
    allowed = {"c", "ct", "ctt", "n"}
    if normalized not in allowed:
        raise InvalidMethodInputError(
            f"Spécification ADF invalide : {regression!r}. "
            "Valeurs autorisées : 'c', 'ct', 'ctt', 'n'."
        )
    return normalized


def _validate_kpss_regression(regression: str) -> str:
    """Valide la spécification déterministe du test KPSS."""
    if not isinstance(regression, str):
        raise InvalidMethodInputError(
            "Le paramètre 'regression' doit valoir 'c' ou 'ct'."
        )
    normalized = regression.strip().lower()
    if normalized not in {"c", "ct"}:
        raise InvalidMethodInputError(
            f"Spécification KPSS invalide : {regression!r}. "
            "Valeurs autorisées : 'c', 'ct'."
        )
    return normalized


def _validate_nlags(value: Any) -> str | int:
    """Valide le nombre de décalages du test KPSS."""
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"auto", "legacy"}:
            return normalized
        raise InvalidMethodInputError(
            f"Valeur invalide pour 'nlags' : {value!r}. "
            "Valeurs autorisées : 'auto', 'legacy' ou un entier >= 1."
        )
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise InvalidMethodInputError(
            "Le paramètre 'nlags' doit valoir 'auto', 'legacy' ou un entier "
            "supérieur ou égal à 1."
        )
    nlags = int(value)
    if nlags < 1:
        raise InvalidMethodInputError(
            f"Le paramètre 'nlags' doit être supérieur ou égal à 1 "
            f"(valeur reçue : {nlags})."
        )
    return nlags


def _normalize_autolag(autolag: str | None) -> str | None:
    """Normalise le critère de sélection automatique des décalages."""
    if autolag is None:
        return None
    if not isinstance(autolag, str):
        raise InvalidMethodInputError(
            "Le paramètre 'autolag' doit valoir None, 'AIC', 'BIC' ou 't-stat'."
        )
    normalized = autolag.strip().lower()
    aliases = {
        "aic": "AIC",
        "bic": "BIC",
        "t-stat": "t-stat",
        "tstat": "t-stat",
        "t_stat": "t-stat",
    }
    if normalized not in aliases:
        raise InvalidMethodInputError(
            f"Critère 'autolag' invalide : {autolag!r}. "
            "Valeurs autorisées : None, 'AIC', 'BIC', 't-stat'."
        )
    return aliases[normalized]


def _normalize_cointegration_method(method: str) -> str:
    """Normalise la méthode de cointégration demandée."""
    if not isinstance(method, str):
        raise InvalidMethodInputError(
            "Le paramètre 'method' doit valoir 'auto', 'engle_granger' ou "
            "'johansen'."
        )
    normalized = method.strip().lower().replace("-", "_")
    aliases = {
        "auto": "auto",
        "engle_granger": "engle_granger",
        "eg": "engle_granger",
        "englegranger": "engle_granger",
        "johansen": "johansen",
    }
    if normalized not in aliases:
        raise InvalidMethodInputError(
            f"Méthode de cointégration invalide : {method!r}. "
            "Valeurs autorisées : 'auto', 'engle_granger', 'johansen'."
        )
    return aliases[normalized]


def _validate_coint_trend(trend: str, method: str) -> str:
    """Valide la spécification déterministe de la relation de cointégration."""
    if not isinstance(trend, str):
        raise InvalidMethodInputError(
            "Le paramètre 'trend' doit être une chaîne ('n', 'c', 'ct' ou "
            "'ctt')."
        )
    normalized = trend.strip().lower()
    allowed = {"n", "c", "ct", "ctt"} if method == "engle_granger" else {
        "n",
        "c",
        "ct",
    }
    if normalized not in allowed:
        raise InvalidMethodInputError(
            f"Spécification '{trend}' invalide pour la méthode {method}. "
            f"Valeurs autorisées : {', '.join(sorted(allowed))}."
        )
    return normalized


def _ensure_non_constant(series: pd.Series, label: str) -> None:
    """Rejette explicitement une série constante (test dégénéré)."""
    if series.nunique(dropna=True) <= 1:
        raise InvalidMethodInputError(
            f"La série '{label}' est constante : le test statistique est "
            "dégénéré et ne peut pas être interprété."
        )


def _coerce_float(value: Any, label: str) -> float:
    """Convertit en flottant fini ou lève une erreur explicite."""
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise InvalidMethodInputError(
            f"Le test n'a pas produit de {label} numérique valide."
        ) from exc
    if not math.isfinite(numeric):
        raise InvalidMethodInputError(
            f"Le test n'a pas produit de {label} finie ; le résultat serait "
            "trompeur."
        )
    return numeric


def _critical_values_dict(critical_values: Any) -> dict[str, float]:
    """Convertit les valeurs critiques d'un test en dictionnaire JSON."""
    result: dict[str, float] = {}
    if isinstance(critical_values, dict):
        for key, value in critical_values.items():
            numeric = float(value)
            if math.isfinite(numeric):
                result[str(key)] = numeric
    return result


# ============================================================================
# ADF
# ============================================================================


def _generate_adf_code(params: dict[str, Any]) -> str:
    """Génère un script Python autonome pour le test ADF."""
    time = params.get("time", "date")
    value = params.get("value", "value")
    regression = params.get("regression", "c")
    maxlag = params.get("maxlag")
    autolag = params.get("autolag", "AIC")
    return f'''import pandas as pd
from statsmodels.tsa.stattools import adfuller

# 1. Chargement et mise en forme de la série
df = pd.read_csv("donnees.csv")
df["{time}"] = pd.to_datetime(df["{time}"])
df = df.dropna(subset=["{time}", "{value}"]).sort_values("{time}")
series = df["{value}"].to_numpy(dtype=float)

# 2. Test de racine unitaire d'Augmented Dickey-Fuller
adf_result = adfuller(
    series,
    maxlag={maxlag!r},
    regression={regression!r},
    autolag={autolag!r},
)
statistic, p_value, n_lags, n_obs, critical_values = adf_result[:5]
print(f"ADF = {{statistic:.6f}}, p-value = {{p_value:.6f}}, lags = {{n_lags}}")
print("Valeurs critiques :", critical_values)
'''


def run_adf_test(
    df: pd.DataFrame,
    time: str,
    value: str,
    regression: str = "c",
    maxlag: int | None = None,
    autolag: str | None = "AIC",
) -> AnalysisResult:
    """Exécute un test de racine unitaire d'Augmented Dickey-Fuller.

    Hypothèse nulle : la série possède une racine unitaire (non
    stationnarité). Le rejet de H0 (``p < 0,05``) indique une stationnarité.
    Une non-stationnarité probable produit le diagnostic
    ``NON_STATIONARY_SERIES``.

    Args:
        df: DataFrame contenant les données.
        time: Nom de la colonne temporelle (``datetime`` régulière).
        value: Nom de la colonne numérique des valeurs.
        regression: Spécification déterministe : ``"c"`` (constante), ``"ct"``
            (constante + tendance, équivalent à ``tseries::adf.test``),
            ``"ctt"`` (constante + tendance quadratique) ou ``"n"`` (aucune).
        maxlag: Nombre maximal de décalages inclus (``None`` = défaut
            statsmodels/R).
        autolag: Critère de sélection automatique : ``"AIC"``, ``"BIC"``,
            ``"t-stat"`` ou ``None`` (décalage fixé par ``maxlag``).

    Returns:
        ``AnalysisResult`` contenant la statistique, la p-value, le nombre de
        décalages et les valeurs critiques.

    Raises:
        DependencyMissingError: Si statsmodels n'est pas installé.
        InvalidMethodInputError: Si les données ou les paramètres ne
            respectent pas la convention temporelle ou si le test est
            dégénéré.
    """
    try:
        import statsmodels
        from statsmodels.tsa.stattools import adfuller
    except ImportError as exc:
        raise DependencyMissingError("statsmodels") from exc

    validated = validate_timeseries_inputs(df, time, value)
    series = validated.series
    n_obs = len(series)
    if n_obs < ADF_SPEC.min_sample_size:
        raise InvalidMethodInputError(
            f"Observations insuffisantes pour le test ADF : {n_obs} "
            f"(minimum requis : {ADF_SPEC.min_sample_size})."
        )
    _ensure_non_constant(series, value)

    regression_norm = _validate_adf_regression(regression)
    maxlag_int = _validate_optional_lag(maxlag, "maxlag")
    autolag_norm = _normalize_autolag(autolag)

    try:
        adf_output: Any = adfuller(
            series.to_numpy(dtype=float),
            maxlag=maxlag_int,
            regression=regression_norm,
            autolag=autolag_norm,
            result_object=False,
        )
    except (ValueError, TypeError) as exc:
        raise InvalidMethodInputError(
            f"Le test ADF n'a pas pu être calculé avec ces paramètres : {exc}"
        ) from exc

    if len(adf_output) == 5:
        statistic, p_value, used_lag, n_obs_used, critical_values = adf_output
        icbest = None
    else:
        (
            statistic,
            p_value,
            used_lag,
            n_obs_used,
            critical_values,
            icbest,
        ) = adf_output

    stat_value = _coerce_float(statistic, "statistique")
    p_float = _coerce_float(p_value, "p-value")
    lags_used = int(used_lag)
    observations_used = int(n_obs_used)
    crit = _critical_values_dict(critical_values)
    ic_best_float: float | None = None
    if icbest is not None:
        try:
            candidate = float(icbest)
            if math.isfinite(candidate):
                ic_best_float = candidate
        except (TypeError, ValueError):
            ic_best_float = None

    diagnostics = check_stationarity(
        p_value=p_float,
        test="adf",
        null_hypothesis="unit_root",
        alpha=SD_ALPHA,
        variable=value,
        extra_details={
            "statistic": stat_value,
            "regression": regression_norm,
            "autolag": autolag_norm,
            "n_lags": lags_used,
        },
    )

    estimates: dict[str, Any] = {
        "statistic": stat_value,
        "p_value": p_float,
        "n_lags": lags_used,
        "n_obs_used": observations_used,
    }
    if ic_best_float is not None:
        estimates["ic_best"] = ic_best_float

    execution_log = [
        (
            f"Série temporelle validée : {n_obs} observations, "
            f"fréquence {validated.frequency}."
        ),
        (
            "Test ADF exécuté "
            f"(regression={regression_norm}, maxlag={maxlag_int}, "
            f"autolag={autolag_norm}) : "
            f"statistique={stat_value:.6f}, p-value={p_float:.6f}, "
            f"lags={lags_used}."
        ),
    ]

    generated_code = _generate_adf_code(
        {
            "time": time,
            "value": value,
            "regression": regression_norm,
            "maxlag": maxlag_int,
            "autolag": autolag_norm,
        }
    )

    return AnalysisResult(
        method=ADF_SPEC.method_id,
        dataset_id="",
        variables={time: {"role": "time"}, value: {"role": "value"}},
        sample_size=observations_used,
        preprocessing=list(validated.preprocessing),
        estimates=estimates,
        standard_errors={},
        confidence_intervals={},
        p_values={"overall": p_float},
        model_metrics={
            "method_family": ADF_SPEC.family,
            "test": "adf",
            "regression": regression_norm,
            "maxlag": maxlag_int,
            "autolag": autolag_norm,
            "alpha": SD_ALPHA,
            "critical_values": crit,
            "n_obs_used": observations_used,
            "n_obs_dropped": validated.n_obs_dropped,
            "frequency": validated.frequency,
            "raw_frequency": validated.raw_frequency,
        },
        diagnostics=diagnostics,
        warnings=[],
        assumptions_checked=list(ADF_SPEC.assumptions),
        generated_code=generated_code,
        execution_log=execution_log,
        software_versions={
            "statsmodels": statsmodels.__version__,
            "pandas": pd.__version__,
        },
    )


# ============================================================================
# KPSS
# ============================================================================


def _generate_kpss_code(params: dict[str, Any]) -> str:
    """Génère un script Python autonome pour le test KPSS."""
    time = params.get("time", "date")
    value = params.get("value", "value")
    regression = params.get("regression", "c")
    nlags = params.get("nlags", "auto")
    return f'''import pandas as pd
from statsmodels.tsa.stattools import kpss

# 1. Chargement et mise en forme de la série
df = pd.read_csv("donnees.csv")
df["{time}"] = pd.to_datetime(df["{time}"])
df = df.dropna(subset=["{time}", "{value}"]).sort_values("{time}")
series = df["{value}"].to_numpy(dtype=float)

# 2. Test de stationnarité KPSS
statistic, p_value, n_lags, critical_values = kpss(
    series,
    regression={regression!r},
    nlags={nlags!r},
)
print(f"KPSS = {{statistic:.6f}}, p-value = {{p_value:.6f}}, lags = {{n_lags}}")
print("Valeurs critiques :", critical_values)
'''


def run_kpss_test(
    df: pd.DataFrame,
    time: str,
    value: str,
    regression: str = "c",
    nlags: str | int = "auto",
) -> AnalysisResult:
    """Exécute un test de stationnarité KPSS.

    Hypothèse nulle : la série est stationnaire (au niveau pour ``"c"``, ou
    autour d'une tendance déterministe pour ``"ct"``). Le rejet de H0
    (``p < 0,05``) indique une non-stationnarité probable et produit le
    diagnostic ``NON_STATIONARY_SERIES``.

    Args:
        df: DataFrame contenant les données.
        time: Nom de la colonne temporelle (``datetime`` régulière).
        value: Nom de la colonne numérique des valeurs.
        regression: Spécification déterministe : ``"c"`` (niveau, équivalent à
            ``tseries::kpss.test(null = "Level")``) ou ``"ct"`` (tendance,
            ``null = "Trend"``).
        nlags: Nombre de décalages de la correction de Newey-West :
            ``"auto"`` (défaut statsmodels), ``"legacy"`` ou entier >= 1.

    Returns:
        ``AnalysisResult`` contenant la statistique, la p-value, le nombre de
        décalages et les valeurs critiques.

    Raises:
        DependencyMissingError: Si statsmodels n'est pas installé.
        InvalidMethodInputError: Si les données ou les paramètres ne
            respectent pas la convention temporelle ou si le test est
            dégénéré.
    """
    try:
        import statsmodels
        from statsmodels.tools.sm_exceptions import InterpolationWarning
        from statsmodels.tsa.stattools import kpss
    except ImportError as exc:
        raise DependencyMissingError("statsmodels") from exc

    validated = validate_timeseries_inputs(df, time, value)
    series = validated.series
    n_obs = len(series)
    if n_obs < KPSS_SPEC.min_sample_size:
        raise InvalidMethodInputError(
            f"Observations insuffisantes pour le test KPSS : {n_obs} "
            f"(minimum requis : {KPSS_SPEC.min_sample_size})."
        )
    _ensure_non_constant(series, value)

    regression_norm = _validate_kpss_regression(regression)
    nlags_value = _validate_nlags(nlags)

    try:
        with warnings.catch_warnings(record=True) as warning_records:
            warnings.simplefilter("always", InterpolationWarning)
            statistic, p_value, used_lags, critical_values = kpss(
                series.to_numpy(dtype=float),
                regression=regression_norm,
                nlags=nlags_value,
                result_object=False,
            )
        warning_messages = [
            (
                f"Test KPSS : la statistique est hors de la plage de la table "
                f"de p-values ; la p-value renvoyée "
                f"({float(p_value):.4g}) est une borne et doit être "
                "interprétée avec prudence."
            )
            for record in warning_records
            if issubclass(record.category, InterpolationWarning)
        ]
    except (ValueError, TypeError) as exc:
        raise InvalidMethodInputError(
            f"Le test KPSS n'a pas pu être calculé avec ces paramètres : {exc}"
        ) from exc

    stat_value = _coerce_float(statistic, "statistique")
    p_float = _coerce_float(p_value, "p-value")
    lags_used = int(used_lags)
    crit = _critical_values_dict(critical_values)

    diagnostics = check_stationarity(
        p_value=p_float,
        test="kpss",
        null_hypothesis="stationarity",
        alpha=SD_ALPHA,
        variable=value,
        extra_details={
            "statistic": stat_value,
            "regression": regression_norm,
            "nlags": lags_used,
        },
    )

    execution_log = [
        (
            f"Série temporelle validée : {n_obs} observations, "
            f"fréquence {validated.frequency}."
        ),
        (
            "Test KPSS exécuté "
            f"(regression={regression_norm}, nlags={nlags_value!r}) : "
            f"statistique={stat_value:.6f}, p-value={p_float:.6f}, "
            f"lags={lags_used}."
        ),
    ]

    generated_code = _generate_kpss_code(
        {
            "time": time,
            "value": value,
            "regression": regression_norm,
            "nlags": nlags_value,
        }
    )

    return AnalysisResult(
        method=KPSS_SPEC.method_id,
        dataset_id="",
        variables={time: {"role": "time"}, value: {"role": "value"}},
        sample_size=n_obs,
        preprocessing=list(validated.preprocessing),
        estimates={
            "statistic": stat_value,
            "p_value": p_float,
            "n_lags": lags_used,
            "n_obs_used": n_obs,
        },
        standard_errors={},
        confidence_intervals={},
        p_values={"overall": p_float},
        model_metrics={
            "method_family": KPSS_SPEC.family,
            "test": "kpss",
            "regression": regression_norm,
            "nlags": lags_used,
            "alpha": SD_ALPHA,
            "critical_values": crit,
            "n_obs_used": n_obs,
            "n_obs_dropped": validated.n_obs_dropped,
            "frequency": validated.frequency,
            "raw_frequency": validated.raw_frequency,
        },
        diagnostics=diagnostics,
        warnings=warning_messages,
        assumptions_checked=list(KPSS_SPEC.assumptions),
        generated_code=generated_code,
        execution_log=execution_log,
        software_versions={
            "statsmodels": statsmodels.__version__,
            "pandas": pd.__version__,
        },
    )


# ============================================================================
# Cointégration
# ============================================================================


def _generate_cointegration_code(params: dict[str, Any]) -> str:
    """Génère un script Python autonome pour le test de cointégration."""
    time = params.get("time", "date")
    variables = [str(variable) for variable in params.get("variables") or []]
    method = str(params.get("method", "auto"))
    if method == "auto":
        method = "engle_granger" if len(variables) == 2 else "johansen"
    trend = params.get("trend", "c")

    if method == "engle_granger":
        y0 = variables[0] if len(variables) >= 1 else "y"
        y1 = variables[1] if len(variables) >= 2 else "x"
        maxlag = params.get("maxlag")
        autolag = params.get("autolag", "aic")
        return f'''import pandas as pd
from statsmodels.tsa.stattools import coint

# 1. Chargement et mise en forme des séries
df = pd.read_csv("donnees.csv")
df["{time}"] = pd.to_datetime(df["{time}"])
df = df.dropna(subset=["{time}", "{y0}", "{y1}"]).sort_values("{time}")
y0 = df["{y0}"].to_numpy(dtype=float)
y1 = df["{y1}"].to_numpy(dtype=float)

# 2. Test de cointégration d'Engle-Granger
statistic, p_value, critical_values = coint(
    y0,
    y1,
    trend={trend!r},
    maxlag={maxlag!r},
    autolag={autolag!r},
)
print(f"Engle-Granger = {{statistic:.6f}}, p-value = {{p_value:.6f}}")
print("Valeurs critiques :", critical_values)
'''

    det_order = {"n": -1, "c": 0, "ct": 1}.get(str(trend).lower(), 0)
    k_ar_diff = int(params.get("k_ar_diff", 1))
    columns = ", ".join(f'"{variable}"' for variable in variables) or '"y", "x"'
    subset = ", ".join(
        f'"{variable}"'
        for variable in (variables or ["y", "x"])
    )
    return f'''import pandas as pd
from statsmodels.tsa.vector_ar.vecm import coint_johansen

# 1. Chargement et mise en forme des séries
df = pd.read_csv("donnees.csv")
df["{time}"] = pd.to_datetime(df["{time}"])
df = df.dropna(subset=["{time}", {subset}]).sort_values("{time}")
data = df[[{columns}]].to_numpy(dtype=float)

# 2. Test de cointégration de Johansen (trace et valeur propre maximale)
result = coint_johansen(data, det_order={det_order}, k_ar_diff={k_ar_diff})
print("Statistiques de trace :", result.lr1)
print("Valeurs critiques (90%, 95%, 99%) :")
print(result.cvt)
print("Statistiques de valeur propre maximale :", result.lr2)
print("Valeurs critiques (90%, 95%, 99%) :")
print(result.cvm)
'''


def run_cointegration_test(
    df: pd.DataFrame,
    time: str,
    variables: Sequence[str],
    method: str = "auto",
    trend: str = "c",
    maxlag: int | None = None,
    autolag: str | None = "aic",
    k_ar_diff: int = 1,
) -> AnalysisResult:
    """Exécute un test de cointégration d'Engle-Granger ou de Johansen.

    * ``engle_granger`` : test bivarié (exactement deux variables) ; H0 =
      absence de cointégration, rejetée si ``p < 0,05``.
    * ``johansen`` : test multivarié (au moins deux variables) ; le rang de
      cointégration est estimé au seuil de 5 % par les tests de trace.
    * ``auto`` : Engle-Granger pour deux variables, Johansen au-delà.

    L'absence de cointégration produit le diagnostic
    ``NON_STATIONARY_SERIES``.

    Args:
        df: DataFrame contenant les données.
        time: Nom de la colonne temporelle commune.
        variables: Noms des variables numériques à tester.
        method: ``"auto"``, ``"engle_granger"`` ou ``"johansen"``.
        trend: Spécification déterministe : ``"n"`` (aucune), ``"c"``
            (constante), ``"ct"`` (tendance) ; ``"ctt"`` est acceptée
            uniquement pour Engle-Granger.
        maxlag: Décalages maximaux pour Engle-Granger (``None`` = défaut).
        autolag: Critère de sélection des décalages pour Engle-Granger
            (``"aic"``, ``"bic"``, ``"t-stat"`` ou ``None``).
        k_ar_diff: Nombre de décalages en différences pour Johansen (entier
            >= 0, défaut 1).

    Returns:
        ``AnalysisResult`` contenant la statistique et la p-value
        (Engle-Granger) ou les statistiques de trace/valeur propre et le rang
        de cointégration (Johansen).

    Raises:
        DependencyMissingError: Si statsmodels n'est pas installé.
        InvalidMethodInputError: Si les données ou les paramètres ne
            respectent pas la convention temporelle ou les contraintes de la
            méthode.
    """
    try:
        import statsmodels
        from statsmodels.tsa.stattools import coint
        from statsmodels.tsa.vector_ar.vecm import coint_johansen
    except ImportError as exc:
        raise DependencyMissingError("statsmodels") from exc

    validated = validate_multivariate_timeseries(df, time, variables)
    frame = validated.frame
    variable_list = validated.variables
    n_variables = len(variable_list)
    if n_variables < 2:
        raise InvalidMethodInputError(
            "Le test de cointégration requiert au moins deux variables."
        )

    method_norm = _normalize_cointegration_method(method)
    if method_norm == "auto":
        method_norm = "engle_granger" if n_variables == 2 else "johansen"
    if method_norm == "engle_granger" and n_variables != 2:
        raise InvalidMethodInputError(
            "Le test d'Engle-Granger est bivarié : fournissez exactement deux "
            f"variables (reçu : {n_variables}). Utilisez 'johansen' pour un "
            "système multivarié."
        )

    trend_norm = _validate_coint_trend(trend, method_norm)
    n_obs = len(frame)
    if n_obs < COINTEGRATION_SPEC.min_sample_size:
        raise InvalidMethodInputError(
            f"Observations insuffisantes pour le test de cointégration : "
            f"{n_obs} (minimum requis : "
            f"{COINTEGRATION_SPEC.min_sample_size})."
        )
    for variable in variable_list:
        _ensure_non_constant(frame[variable], variable)

    maxlag_int = _validate_optional_lag(maxlag, "maxlag")
    autolag_norm = _normalize_autolag(autolag)
    k_ar_diff_int = _validate_optional_lag(k_ar_diff, "k_ar_diff")
    assert k_ar_diff_int is not None

    preprocessing = list(validated.preprocessing)
    execution_log = [
        (
            f"Séries temporelles validées : {n_obs} observations, "
            f"{n_variables} variables, fréquence {validated.frequency}."
        ),
    ]

    if method_norm == "engle_granger":
        y0 = frame[variable_list[0]].to_numpy(dtype=float)
        y1 = frame[variable_list[1]].to_numpy(dtype=float)
        try:
            statistic, p_value, critical_values = coint(
                y0,
                y1,
                trend=trend_norm,
                maxlag=maxlag_int,
                autolag=autolag_norm,
            )
        except (ValueError, TypeError) as exc:
            raise InvalidMethodInputError(
                "Le test d'Engle-Granger n'a pas pu être calculé avec ces "
                f"paramètres : {exc}"
            ) from exc

        stat_value = _coerce_float(statistic, "statistique")
        p_float = _coerce_float(p_value, "p-value")
        crit_array = np.asarray(critical_values, dtype=float).ravel()
        crit: dict[str, float] = {}
        for index, label in enumerate(("1%", "5%", "10%")):
            if index < crit_array.size and math.isfinite(float(crit_array[index])):
                crit[label] = float(crit_array[index])

        diagnostics = check_cointegration(
            method="engle_granger",
            p_value=p_float,
            n_variables=n_variables,
            variables=variable_list,
            alpha=SD_ALPHA,
        )

        estimates: dict[str, Any] = {
            "statistic": stat_value,
            "p_value": p_float,
            "n_obs_used": n_obs,
        }
        p_values = {"overall": p_float}
        model_metrics: dict[str, Any] = {
            "method_family": COINTEGRATION_SPEC.family,
            "method": "engle_granger",
            "trend": trend_norm,
            "maxlag": maxlag_int,
            "autolag": autolag_norm,
            "alpha": SD_ALPHA,
            "critical_values": crit,
            "n_variables": n_variables,
            "n_obs_used": n_obs,
            "n_obs_dropped": validated.n_obs_dropped,
            "frequency": validated.frequency,
            "raw_frequency": validated.raw_frequency,
        }
        execution_log.append(
            "Test d'Engle-Granger exécuté "
            f"(trend={trend_norm}, maxlag={maxlag_int}, "
            f"autolag={autolag_norm}) : statistique={stat_value:.6f}, "
            f"p-value={p_float:.6f}."
        )
    else:
        data = frame[variable_list].to_numpy(dtype=float)
        det_order = {"n": -1, "c": 0, "ct": 1}[trend_norm]
        try:
            johansen_result = coint_johansen(
                data,
                det_order=det_order,
                k_ar_diff=k_ar_diff_int,
            )
        except (ValueError, TypeError, np.linalg.LinAlgError) as exc:
            raise InvalidMethodInputError(
                "Le test de Johansen n'a pas pu être calculé avec ces "
                f"paramètres : {exc}"
            ) from exc

        lr1 = np.asarray(johansen_result.lr1, dtype=float).ravel()
        lr2 = np.asarray(johansen_result.lr2, dtype=float).ravel()
        cvt = np.asarray(johansen_result.cvt, dtype=float)
        cvm = np.asarray(johansen_result.cvm, dtype=float)
        if not (
            np.isfinite(lr1).all()
            and np.isfinite(lr2).all()
            and np.isfinite(cvt).all()
            and np.isfinite(cvm).all()
        ):
            raise InvalidMethodInputError(
                "Le test de Johansen a produit des statistiques non finies ; "
                "le résultat serait trompeur."
            )

        non_rejections = np.where(lr1 <= cvt[:, 1])[0]
        rank = int(non_rejections[0]) if non_rejections.size > 0 else n_variables
        rows: list[dict[str, Any]] = []
        for index in range(n_variables):
            rows.append(
                {
                    "hypothesis": f"r <= {index}",
                    "trace_statistic": float(lr1[index]),
                    "trace_crit_90": float(cvt[index, 0]),
                    "trace_crit_95": float(cvt[index, 1]),
                    "trace_crit_99": float(cvt[index, 2]),
                    "max_eigen_statistic": float(lr2[index]),
                    "max_eigen_crit_90": float(cvm[index, 0]),
                    "max_eigen_crit_95": float(cvm[index, 1]),
                    "max_eigen_crit_99": float(cvm[index, 2]),
                    "reject_5pct": bool(lr1[index] > cvt[index, 1]),
                }
            )

        diagnostics = check_cointegration(
            method="johansen",
            rank=rank,
            n_variables=n_variables,
            variables=variable_list,
            alpha=SD_ALPHA,
        )

        estimates = {
            "trace_statistic_r0": float(lr1[0]),
            "max_eigen_statistic_r0": float(lr2[0]),
            "cointegration_rank": rank,
            "n_obs_used": n_obs,
        }
        p_values = {}
        model_metrics = {
            "method_family": COINTEGRATION_SPEC.family,
            "method": "johansen",
            "trend": trend_norm,
            "det_order": det_order,
            "k_ar_diff": k_ar_diff_int,
            "alpha": SD_ALPHA,
            "cointegration_rank": rank,
            "n_variables": n_variables,
            "n_obs_used": n_obs,
            "n_obs_dropped": validated.n_obs_dropped,
            "frequency": validated.frequency,
            "raw_frequency": validated.raw_frequency,
            "tables": {"johansen": rows},
        }
        execution_log.append(
            "Test de Johansen exécuté "
            f"(trend={trend_norm}, det_order={det_order}, "
            f"k_ar_diff={k_ar_diff_int}) : rang de cointégration au seuil "
            f"{SD_ALPHA:.2f} = {rank}."
        )

    generated_code = _generate_cointegration_code(
        {
            "time": time,
            "variables": variable_list,
            "method": method_norm,
            "trend": trend_norm,
            "maxlag": maxlag_int,
            "autolag": autolag_norm,
            "k_ar_diff": k_ar_diff_int,
        }
    )

    variables_meta: dict[str, Any] = {
        time: {"role": "time"},
    }
    for variable in variable_list:
        variables_meta[variable] = {"role": "variable"}

    return AnalysisResult(
        method=COINTEGRATION_SPEC.method_id,
        dataset_id="",
        variables=variables_meta,
        sample_size=n_obs,
        preprocessing=preprocessing,
        estimates=estimates,
        standard_errors={},
        confidence_intervals={},
        p_values=p_values,
        model_metrics=model_metrics,
        diagnostics=diagnostics,
        warnings=[],
        assumptions_checked=list(COINTEGRATION_SPEC.assumptions),
        generated_code=generated_code,
        execution_log=execution_log,
        software_versions={
            "statsmodels": statsmodels.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    )


# ============================================================================
# Causalité de Granger
# ============================================================================


def _generate_granger_code(params: dict[str, Any]) -> str:
    """Génère un script Python autonome pour le test de Granger."""
    time = params.get("time", "date")
    cause = params.get("cause", "cause")
    effect = params.get("effect", "effect")
    max_lag = int(params.get("max_lag", 1))
    return f'''import pandas as pd
from statsmodels.tsa.stattools import grangercausalitytests

# 1. Chargement et mise en forme des séries
df = pd.read_csv("donnees.csv")
df["{time}"] = pd.to_datetime(df["{time}"])
df = df.dropna(subset=["{time}", "{effect}", "{cause}"]).sort_values("{time}")
data = df[["{effect}", "{cause}"]].to_numpy(dtype=float)

# 2. Tests de causalité de Granger pour les décalages 1 à {max_lag}
results = grangercausalitytests(data, maxlag={max_lag})
for lag, result in results.items():
    tests = result[0]
    f_stat, p_value, df_denom, df_num = tests["ssr_ftest"]
    print(f"Lag {{lag}} : F = {{f_stat:.6f}}, p = {{p_value:.6f}}")
'''


def run_granger_causality(
    df: pd.DataFrame,
    time: str,
    cause: str,
    effect: str,
    max_lag: int = 1,
) -> AnalysisResult:
    """Exécute un test de causalité de Granger de ``cause`` vers ``effect``.

    Hypothèse nulle à chaque décalage : les valeurs passées de ``cause``
    n'améliorent pas la prévision de ``effect`` au-delà des valeurs passées de
    ``effect`` (absence de causalité de Granger). Le rejet de H0
    (``p < 0,05``) indique une causalité prédictive de Granger.

    Avertissement : la causalité de Granger ne démontre pas une relation
    causale au sens causal ; ce point est explicitement rappelé dans
    ``warnings`` (voir Phase 24).

    Args:
        df: DataFrame contenant les données.
        time: Nom de la colonne temporelle commune.
        cause: Nom de la variable candidate cause (variable explicative
            retardée, seconde colonne de ``grangercausalitytests``).
        effect: Nom de la variable candidate effet (variable cible retardée).
        max_lag: Décalage maximal testé (entier >= 1).

    Returns:
        ``AnalysisResult`` contenant, pour chaque décalage, la statistique F et
        la p-value dans ``model_metrics["tables"]["granger_tests"]``.

    Raises:
        DependencyMissingError: Si statsmodels n'est pas installé.
        InvalidMethodInputError: Si les données ou les paramètres ne
            respectent pas la convention temporelle ou si l'échantillon est
            insuffisant.
    """
    try:
        import statsmodels
        from statsmodels.tsa.stattools import grangercausalitytests
    except ImportError as exc:
        raise DependencyMissingError("statsmodels") from exc

    max_lag_int = _validate_positive_lag(max_lag, "max_lag")
    validated = validate_multivariate_timeseries(df, time, [effect, cause])
    frame = validated.frame
    n_obs = len(frame)
    minimum_required = 3 * max_lag_int + 2
    if n_obs < minimum_required:
        raise InvalidMethodInputError(
            f"Observations insuffisantes pour le test de Granger avec "
            f"max_lag={max_lag_int} : {n_obs} observations, au moins "
            f"{minimum_required} requises."
        )
    for variable in (effect, cause):
        _ensure_non_constant(frame[variable], variable)

    data = frame[[effect, cause]].to_numpy(dtype=float)
    try:
        results = grangercausalitytests(data, maxlag=max_lag_int)
    except (ValueError, TypeError) as exc:
        raise InvalidMethodInputError(
            "Le test de causalité de Granger n'a pas pu être calculé : "
            f"{exc}"
        ) from exc

    rows: list[dict[str, Any]] = []
    p_values: dict[str, float] = {}
    estimates: dict[str, Any] = {}
    best_lag = 1
    best_p = math.inf
    for lag in range(1, max_lag_int + 1):
        tests = results[lag][0]
        f_stat, p_f, df_denom, df_num = tests["ssr_ftest"]
        f_value = _coerce_float(f_stat, "statistique F")
        p_value = _coerce_float(p_f, "p-value")
        rows.append(
            {
                "lag": lag,
                "f_statistic": f_value,
                "p_value": p_value,
                "df_denom": int(df_denom),
                "df_num": int(df_num),
                "reject_5pct": bool(p_value < SD_ALPHA),
            }
        )
        p_values[f"lag_{lag}"] = p_value
        estimates[f"f_stat_lag_{lag}"] = f_value
        estimates[f"p_value_lag_{lag}"] = p_value
        if p_value < best_p:
            best_p = p_value
            best_lag = lag

    estimates["best_lag"] = best_lag

    warnings = [
        (
            "La causalité de Granger est une causalité prédictive : elle "
            "indique que les valeurs passées de la cause améliorent la "
            "prévision de l'effet. Elle ne démontre pas une relation causale "
            "au sens causal et doit être interprétée avec prudence (voir "
            "Phase 24)."
        )
    ]

    execution_log = [
        (
            f"Séries temporelles validées : {n_obs} observations, "
            f"fréquence {validated.frequency}."
        ),
        (
            "Test de causalité de Granger exécuté "
            f"(cause={cause}, effect={effect}, max_lag={max_lag_int}) : "
            + ", ".join(
                f"lag {row['lag']} F={row['f_statistic']:.6f} "
                f"p={row['p_value']:.6f}"
                for row in rows
            )
            + "."
        ),
    ]

    generated_code = _generate_granger_code(
        {
            "time": time,
            "cause": cause,
            "effect": effect,
            "max_lag": max_lag_int,
        }
    )

    return AnalysisResult(
        method=GRANGER_SPEC.method_id,
        dataset_id="",
        variables={
            time: {"role": "time"},
            effect: {"role": "effect"},
            cause: {"role": "cause"},
        },
        sample_size=n_obs,
        preprocessing=list(validated.preprocessing),
        estimates=estimates,
        standard_errors={},
        confidence_intervals={},
        p_values=p_values,
        model_metrics={
            "method_family": GRANGER_SPEC.family,
            "test": "granger_causality",
            "cause": cause,
            "effect": effect,
            "max_lag": max_lag_int,
            "alpha": SD_ALPHA,
            "n_obs_total": n_obs,
            "effective_n_obs": n_obs - max_lag_int,
            "n_obs_dropped": validated.n_obs_dropped,
            "frequency": validated.frequency,
            "raw_frequency": validated.raw_frequency,
            "tables": {"granger_tests": rows},
        },
        diagnostics=[],
        warnings=warnings,
        assumptions_checked=list(GRANGER_SPEC.assumptions),
        generated_code=generated_code,
        execution_log=execution_log,
        software_versions={
            "statsmodels": statsmodels.__version__,
            "pandas": pd.__version__,
        },
    )


register_method(ADF_SPEC, run_adf_test)
register_method(KPSS_SPEC, run_kpss_test)
register_method(COINTEGRATION_SPEC, run_cointegration_test)
register_method(GRANGER_SPEC, run_granger_causality)
register_codegen(ADF_SPEC.method_id, _generate_adf_code)
register_codegen(KPSS_SPEC.method_id, _generate_kpss_code)
register_codegen(COINTEGRATION_SPEC.method_id, _generate_cointegration_code)
register_codegen(GRANGER_SPEC.method_id, _generate_granger_code)
