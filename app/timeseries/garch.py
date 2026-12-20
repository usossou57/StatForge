"""Modélisation GARCH / ARCH de la volatilité (Phase 22 T22.5).

Le module expose ``run_garch`` enregistré dans le registre central des
méthodes et dans le registre de génération de code. La convention temporelle
de la Phase 22 est appliquée via ``validate_timeseries_inputs`` : colonne
``datetime`` régulière (``D``, ``W``, ``M``, ``Q`` ou ``Y``), valeurs
manquantes internes rejetées, valeurs manquantes en début/fin rognées.

La modélisation est déléguée à ``arch.univariate.arch_model``. Les
diagnostics portent sur la convergence de l'optimiseur et sur
l'autocorrélation des résidus standardisés (test de Ljung-Box,
``AUTOCORRELATED_RESIDUALS``).
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Literal, cast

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

GARCH_SPEC = MethodSpec(
    method_id="garch",
    label_fr="Modèle GARCH / ARCH de volatilité",
    family="timeseries",
    engine="python",
    outcome_types=["continuous"],
    predictor_types=[],
    min_sample_size=30,
    assumptions=[
        "Série indexée par une colonne datetime régulière",
        "Fréquence constante déclarée (D, W, M, Q ou Y)",
        "Variance conditionnelle positive et stationnaire (alpha + beta < 1)",
        "Résidus standardisés sans autocorrélation (Ljung-Box)",
    ],
    reference_impl="arch.univariate.arch_model",
    r_reference="rugarch::ugarchfit",
    phase=22,
    extra="timeseries",
    default_params={
        "p": 1,
        "q": 1,
        "mean": "Constant",
        "dist": "normal",
    },
)

LJUNG_BOX_MAX_LAGS = 10

_MeanModel = Literal["constant", "zero", "ls", "ar", "arx", "har", "harx"]
_DistModel = Literal[
    "normal", "gaussian", "t", "studentst", "skewstudent", "skewt", "ged", "generalized error"
]

_VALID_MEAN_MODELS: dict[str, tuple[_MeanModel, str]] = {
    "constant": ("constant", "Constant"),
    "zero": ("zero", "Zero"),
    "ar": ("ar", "AR"),
    "arx": ("arx", "ARX"),
    "ls": ("ls", "LS"),
    "har": ("har", "HAR"),
    "harx": ("harx", "HARX"),
}

_VALID_DISTRIBUTIONS: dict[str, _DistModel] = {
    "normal": "normal",
    "gaussian": "normal",
    "t": "t",
    "studentst": "t",
    "students_t": "t",
    "skewstudent": "skewstudent",
    "skewt": "skewstudent",
    "ged": "ged",
    "generalized error": "ged",
}


def _validate_non_negative_int(name: str, value: Any, minimum: int = 0) -> int:
    """Valide un entier >= ``minimum``."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        kind = "supérieur ou égal à 1" if minimum == 1 else "supérieur ou égal à 0"
        raise InvalidMethodInputError(
            f"Le paramètre '{name}' doit être un entier {kind}."
        )
    integer = int(value)
    if integer < minimum:
        kind = "supérieur ou égal à 1" if minimum == 1 else "supérieur ou égal à 0"
        raise InvalidMethodInputError(
            f"Le paramètre '{name}' doit être un entier {kind} (reçu : {integer})."
        )
    return integer


def _validate_mean(value: Any) -> tuple[_MeanModel, str]:
    """Valide et normalise le modèle de moyenne."""
    if not isinstance(value, str) or not value.strip():
        allowed = ", ".join(sorted(label for _, label in _VALID_MEAN_MODELS.values()))
        raise InvalidMethodInputError(
            f"Le paramètre 'mean' doit être une chaîne parmi : {allowed}."
        )
    normalized = _VALID_MEAN_MODELS.get(value.strip().lower())
    if normalized is None:
        allowed = ", ".join(sorted(label for _, label in _VALID_MEAN_MODELS.values()))
        raise InvalidMethodInputError(
            f"Modèle de moyenne invalide : {value!r}. Valeurs autorisées : {allowed}."
        )
    return normalized


def _validate_dist(value: Any) -> _DistModel:
    """Valide et normalise la loi des innovations."""
    if not isinstance(value, str) or not value.strip():
        allowed = "normal, t, skewstudent, ged"
        raise InvalidMethodInputError(
            f"Le paramètre 'dist' doit être une chaîne parmi : {allowed}."
        )
    normalized = _VALID_DISTRIBUTIONS.get(value.strip().lower())
    if normalized is None:
        allowed = "normal, t, skewstudent, ged"
        raise InvalidMethodInputError(
            f"Distribution invalide : {value!r}. Valeurs autorisées : {allowed}."
        )
    return normalized


def _finite_or_none(value: Any) -> float | None:
    """Convertit une valeur en float fini ou retourne ``None``."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _convergence_status(fit_result: Any) -> tuple[bool | None, Any]:
    """Extrait le statut de convergence d'un résultat ``arch``."""
    flag = getattr(fit_result, "convergence_flag", None)
    if flag is None:
        return None, None
    try:
        flag_int = int(flag)
    except (TypeError, ValueError):
        return None, flag
    # arch : 0 = converged, > 0 = non converged (scipy convention)
    return flag_int == 0, flag_int


def _compute_ljung_box(
    standardized_residuals: np.ndarray,
    model_df: int,
) -> dict[str, Any]:
    """Calcule le test de Ljung-Box sur les résidus standardisés."""
    from statsmodels.stats.diagnostic import acorr_ljungbox

    residuals = np.asarray(standardized_residuals, dtype=float).ravel()
    residuals = residuals[np.isfinite(residuals)]
    if residuals.size == 0:
        raise InvalidMethodInputError(
            "Les résidus standardisés du modèle GARCH sont vides ou non finis : "
            "le diagnostic de Ljung-Box ne peut pas être calculé."
        )

    lags = min(LJUNG_BOX_MAX_LAGS, max(1, residuals.size // 5))
    if lags <= model_df:
        lags = model_df + 1
    if lags > residuals.size - 1:
        raise InvalidMethodInputError(
            "Observations insuffisantes pour le diagnostic de Ljung-Box : "
            f"{int(residuals.size)} résidus pour {lags} décalages requis "
            f"(paramètres ajustés : {model_df}). Simplifiez le modèle ou "
            "fournissez davantage d'observations."
        )

    table = acorr_ljungbox(
        residuals,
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


def _compute_arch_lm(
    standardized_residuals: np.ndarray,
    lags: int = 10,
) -> dict[str, Any] | None:
    """Calcule le test ARCH LM sur les résidus standardisés (informatif)."""
    from statsmodels.stats.diagnostic import het_arch

    residuals = np.asarray(standardized_residuals, dtype=float).ravel()
    residuals = residuals[np.isfinite(residuals)]
    if residuals.size < lags + 3:
        return None
    effective_lags = min(lags, max(1, residuals.size // 5))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            stat, pvalue, _, _ = het_arch(residuals, nlags=effective_lags, ddof=0)
    except (ValueError, np.linalg.LinAlgError):
        return None
    stat_f = _finite_or_none(stat)
    pvalue_f = _finite_or_none(pvalue)
    if stat_f is None or pvalue_f is None:
        return None
    return {
        "statistic": stat_f,
        "p_value": pvalue_f,
        "lags": int(effective_lags),
        "alpha": TIME_SERIES_ALPHA,
    }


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
    params = fit_result.params
    names = list(getattr(params, "index", [])) or list(getattr(fit_result.model, "parameter_names", []))
    values = np.asarray(params, dtype=float).ravel()
    bse = np.asarray(fit_result.std_err, dtype=float).ravel()
    pvalues = np.asarray(fit_result.pvalues, dtype=float).ravel()
    conf_int = np.asarray(fit_result.conf_int(), dtype=float)
    if conf_int.ndim == 1 and conf_int.size == values.size * 2:
        conf_int = conf_int.reshape(values.size, 2)

    estimates: dict[str, float] = {}
    standard_errors: dict[str, float] = {}
    p_values_dict: dict[str, float] = {}
    confidence_intervals: dict[str, tuple[float, float]] = {}
    omitted: list[str] = []

    for index in range(values.size):
        name = str(names[index]) if index < len(names) else f"param_{index}"
        if math.isfinite(float(values[index])):
            estimates[name] = float(values[index])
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


def _generate_garch_code(params: dict[str, Any]) -> str:
    """Génère un script Python autonome pour un modèle GARCH."""
    time = str(params.get("time", "date"))
    value = str(params.get("value", "value"))
    p = _validate_non_negative_int("p", params.get("p", 1), minimum=1)
    q = _validate_non_negative_int("q", params.get("q", 1), minimum=0)
    _, mean = _validate_mean(params.get("mean", "Constant"))
    dist = _validate_dist(params.get("dist", "normal"))

    return f'''import numpy as np
import pandas as pd
from arch import arch_model
from statsmodels.stats.diagnostic import acorr_ljungbox

# 1. Chargement et mise en forme de la série
df = pd.read_csv("donnees.csv")
df[{time!r}] = pd.to_datetime(df[{time!r}])
df = df.dropna(subset=[{time!r}, {value!r}]).sort_values({time!r})
y = pd.Series(
    df[{value!r}].to_numpy(dtype=float),
    index=pd.DatetimeIndex(df[{time!r}]),
    name={value!r},
)

# 2. Ajustement du modèle GARCH
model = arch_model(
    y,
    mean={mean!r},
    vol="GARCH",
    p={p},
    q={q},
    dist={dist!r},
    rescale=False,
)
# Initialisation de la variance alignée sur rugarch (rec.init="all").
model.volatility.backcast = lambda resids: float(np.mean(np.asarray(resids, dtype=float) ** 2))
fit = model.fit(disp="off")
print("Modèle GARCH ajusté.")
print("Paramètres estimés :")
print(fit.params.to_string())
print(
    f"Log-vraisemblance = {{fit.loglikelihood:.6f}}, "
    f"AIC = {{fit.aic:.6f}}, BIC = {{fit.bic:.6f}}"
)
print(f"Convergence (0 = OK) : {{fit.convergence_flag}}")

# 3. Diagnostic de Ljung-Box sur les résidus standardisés
std_resid = np.asarray(fit.std_resid, dtype=float)
std_resid = std_resid[np.isfinite(std_resid)]
model_df = {p} + {q}
lags = min({LJUNG_BOX_MAX_LAGS}, max(1, len(std_resid) // 5))
if lags <= model_df:
    lags = model_df + 1
ljung_box = acorr_ljungbox(std_resid, lags=[lags], model_df=model_df, return_df=True)
print("Ljung-Box (résidus standardisés) :")
print(ljung_box.to_string(index=False))
'''


def run_garch(
    df: pd.DataFrame,
    time: str,
    value: str,
    p: int = 1,
    q: int = 1,
    mean: str = "Constant",
    dist: str = "normal",
) -> AnalysisResult:
    """Ajuste un modèle GARCH(p, q) sur une série temporelle.

    Args:
        df: DataFrame contenant les données.
        time: Nom de la colonne temporelle (datetime régulier).
        value: Nom de la colonne numérique de la série à modéliser.
        p: Ordre ARCH (nombre de retards sur le carré des innovations).
        q: Ordre GARCH (nombre de retards sur la variance conditionnelle).
        mean: Modèle de moyenne (``"Constant"`` ou ``"Zero"`` notamment).
        dist: Loi des innovations (``"normal"``, ``"t"``, ``"skewstudent"``,
            ``"ged"``).

    Returns:
        ``AnalysisResult`` contenant les paramètres estimés, leurs erreurs
        standard, p-values et intervalles de confiance, les critères
        d'information, le test de Ljung-Box des résidus standardisés dans
        ``model_metrics["ljung_box"]`` et les diagnostics associés.

    Raises:
        DependencyMissingError: Si ``arch`` n'est pas installé.
        InvalidMethodInputError: Si la convention temporelle, les paramètres
            ou l'échantillon ne sont pas valides.
    """
    try:
        import arch
        from arch import arch_model
    except ImportError as exc:
        raise DependencyMissingError("arch", extra="timeseries") from exc

    p_validated = _validate_non_negative_int("p", p, minimum=1)
    q_validated = _validate_non_negative_int("q", q, minimum=0)
    mean_arch, mean_label = _validate_mean(mean)
    dist_validated = _validate_dist(dist)

    validated = validate_timeseries_inputs(df, time, value)
    series = validated.series.astype(float)
    n_obs = len(series)
    if n_obs < GARCH_SPEC.min_sample_size:
        raise InvalidMethodInputError(
            f"Observations insuffisantes : {n_obs} "
            f"(minimum requis : {GARCH_SPEC.min_sample_size})."
        )
    if series.nunique(dropna=False) <= 1:
        raise InvalidMethodInputError(
            f"La série '{value}' est constante : le modèle GARCH n'est pas "
            "identifiable."
        )

    preprocessing = list(validated.preprocessing)
    execution_log = [
        (
            f"Série temporelle validée : {n_obs} observations, "
            f"fréquence {validated.frequency}."
        )
    ]

    model = arch_model(
        series,
        mean=mean_arch,
        vol="garch",
        p=p_validated,
        q=q_validated,
        dist=dist_validated,
        rescale=False,
    )
    # Initialisation de la variance alignée sur rugarch (rec.init="all") :
    # variance inconditionnelle sur l'échantillon complet, pour stabiliser la
    # validation croisée R/Python (optimiseurs et backcast différents sinon).
    def _backcast(resids: np.ndarray[Any, Any] | Any) -> float:
        return float(np.mean(np.asarray(resids, dtype=float) ** 2))

    model.volatility.backcast = _backcast  # type: ignore[method-assign]

    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        try:
            fit_result = model.fit(disp="off")
        except (ValueError, TypeError, np.linalg.LinAlgError, RuntimeError) as exc:
            raise InvalidMethodInputError(
                "Le modèle GARCH n'a pas pu être estimé avec ces paramètres : "
                f"{exc}"
            ) from exc

    convergence_messages = [
        str(record.message)
        for record in records
        if issubclass(record.category, (Warning,))
        and "converge" in str(record.message).lower()
    ]
    other_messages = [
        str(record.message)
        for record in records
        if str(record.message) not in convergence_messages
    ]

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
            "L'optimiseur GARCH n'a pas convergé "
            f"(convergence_flag={convergence_flag})."
        )

    std_resid = np.asarray(fit_result.std_resid, dtype=float)
    model_df = p_validated + q_validated
    ljung_box = _compute_ljung_box(std_resid, model_df=model_df)
    arch_lm = _compute_arch_lm(std_resid, lags=10)

    diagnostics = check_arima_convergence(
        type("_ArchFitShim", (), {
            "mle_retvals": {
                "converged": converged,
                "status": convergence_flag,
            }
        })(),
        optimization_warnings=convergence_messages,
    )
    # Adapter le libellé du diagnostic de convergence au modèle GARCH.
    for finding in diagnostics:
        if finding.code == "NONCONVERGENCE":
            finding.details["model"] = "garch"
            finding.message = finding.message.replace(
                "modèle ARIMA", "modèle GARCH"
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

    persistence = None
    alpha_sum = sum(
        float(estimates[key])
        for key in estimates
        if key.lower().startswith("alpha[")
    )
    beta_sum = sum(
        float(estimates[key])
        for key in estimates
        if key.lower().startswith("beta[")
    )
    if any(key.lower().startswith("alpha[") for key in estimates) or any(
        key.lower().startswith("beta[") for key in estimates
    ):
        persistence = alpha_sum + beta_sum
    if persistence is not None and persistence >= 1.0:
        warnings_list.append(
            "La persistance estimée (somme alpha + beta) est supérieure ou "
            "égale à 1 : la variance conditionnelle peut être non stationnaire."
        )

    log_likelihood = _finite_or_none(getattr(fit_result, "loglikelihood", None))
    aic = _finite_or_none(getattr(fit_result, "aic", None))
    bic = _finite_or_none(getattr(fit_result, "bic", None))

    execution_log.append(
        "Modèle GARCH ajusté "
        f"(p={p_validated}, q={q_validated}, mean={mean_label!r}, "
        f"dist={dist_validated!r}) : n_obs={n_obs}, "
        f"log-vraisemblance={log_likelihood if log_likelihood is not None else 'non finie'}."
    )
    execution_log.append(
        "Diagnostic de Ljung-Box des résidus standardisés : "
        f"Q={ljung_box['statistic']:.6f}, p-value={ljung_box['p_value']:.6f}, "
        f"lags={ljung_box['lags']}, model_df={ljung_box['model_df']}."
    )
    if arch_lm is not None:
        execution_log.append(
            "Test ARCH LM sur les résidus standardisés : "
            f"statistique={arch_lm['statistic']:.6f}, "
            f"p-value={arch_lm['p_value']:.6f}, lags={arch_lm['lags']}."
        )

    model_metrics: dict[str, Any] = {
        "method_family": GARCH_SPEC.family,
        "model": "garch",
        "p": p_validated,
        "q": q_validated,
        "mean": mean_label,
        "dist": dist_validated,
        "n_obs_used": n_obs,
        "n_obs_dropped": validated.n_obs_dropped,
        "frequency": validated.frequency,
        "raw_frequency": validated.raw_frequency,
        "log_likelihood": log_likelihood,
        "aic": aic,
        "bic": bic,
        "converged": converged,
        "convergence_flag": convergence_flag,
        "persistence": persistence,
        "ljung_box": ljung_box,
        "arch_lm": arch_lm,
    }

    generated_code = _generate_garch_code(
        {
            "time": time,
            "value": value,
            "p": p_validated,
            "q": q_validated,
            "mean": mean_label,
            "dist": dist_validated,
        }
    )

    return AnalysisResult(
        method=GARCH_SPEC.method_id,
        dataset_id="",
        variables={
            time: {"role": "time"},
            value: {"role": "value"},
        },
        sample_size=n_obs,
        preprocessing=preprocessing,
        estimates=estimates,
        standard_errors=standard_errors,
        confidence_intervals=confidence_intervals,
        p_values=p_values,
        model_metrics=model_metrics,
        diagnostics=diagnostics,
        warnings=warnings_list,
        assumptions_checked=list(GARCH_SPEC.assumptions),
        generated_code=generated_code,
        execution_log=execution_log,
        software_versions={
            "arch": getattr(arch, "__version__", "unknown"),
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    )


register_method(GARCH_SPEC, run_garch)
register_codegen(GARCH_SPEC.method_id, _generate_garch_code)
