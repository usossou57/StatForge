"""Modèles VAR et VECM pour séries temporelles multivariées (Phase 22 T22.4).

Le module expose deux méthodes déterministes enregistrées dans le registre
central et dans le registre de génération de code :

* ``run_var`` : modèle vectoriel autorégressif estimé par OLS équation par
  équation (``statsmodels.tsa.vector_ar.var_model.VAR``), référence R
  ``vars::VAR`` ;
* ``run_vecm`` : modèle vectoriel à correction d'erreur estimé par régression
  de rang réduit (``statsmodels.tsa.vector_ar.vecm.VECM``), référence R
  ``urca::ca.jo``.

La convention temporelle de la Phase 22 est appliquée via
``validate_multivariate_timeseries`` : colonne ``datetime`` régulière
(``D``, ``W``, ``M``, ``Q`` ou ``Y``), valeurs manquantes internes rejetées,
valeurs manquantes en début/fin rognées.

Les fonctions de réponse impulsionnelle (non orthogonalisées et orthogonalisées
par Cholesky de la covariance des résidus, dans l'ordre des variables fourni)
sont exposées dans ``model_metrics["tables"]["irf"]`` et
``model_metrics["tables"]["irf_orthogonalized"]`` sur un horizon fixe
``IRF_PERIODS`` (10 périodes). Les diagnostics portent sur l'autocorrélation
des résidus de chaque équation (Ljung-Box → ``AUTOCORRELATED_RESIDUALS``) et
sur la stabilité du système (``NON_STATIONARY_SERIES``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from app.diagnostics.checks_timeseries import (
    TIME_SERIES_ALPHA,
    check_residual_autocorrelation,
    check_var_stability,
    check_vecm_stability,
)
from app.errors import DependencyMissingError, InvalidMethodInputError
from app.results.codegen import register_codegen
from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, register_method
from app.timeseries.validation import (
    ValidatedMultivariateTimeSeries,
    validate_multivariate_timeseries,
)

# Horizon fixe des fonctions de réponse impulsionnelle (périodes).
IRF_PERIODS = 10

# Règle usuelle du nombre de décalages de Ljung-Box : min(10, n // 5).
LJUNG_BOX_MAX_LAGS = 10

# Spécification déterministe du VECM : constante non restreinte hors relation
# de cointégration, équivalent à urca::ca.jo(ecdet = "none") avec sa constante
# non restreinte par défaut.
VECM_DETERMINISTIC = "co"

# Tolérance numérique pour compter les racines unitaires du VECM.
VECM_UNIT_ROOT_TOLERANCE = 1e-5

VAR_SPEC = MethodSpec(
    method_id="var",
    label_fr="Modèle vectoriel autorégressif (VAR)",
    family="timeseries",
    engine="python",
    outcome_types=["continuous"],
    predictor_types=["continuous"],
    min_sample_size=20,
    assumptions=[
        "Séries indexées par une colonne datetime régulière commune",
        "Fréquence constante déclarée (D, W, M, Q ou Y)",
        "Séries non constantes et matrice de régresseurs de plein rang",
        "Séries stationnaires (ou correctement différenciées) pour l'inférence usuelle",
        "Résidus sans autocorrélation (Ljung-Box par équation)",
        "Orthogonalisation de Cholesky selon l'ordre des variables fourni",
    ],
    reference_impl="statsmodels.tsa.vector_ar.var_model.VAR",
    r_reference="vars::VAR",
    phase=22,
    extra=None,
    default_params={"max_lag": 1},
)

VECM_SPEC = MethodSpec(
    method_id="vecm",
    label_fr="Modèle vectoriel à correction d'erreur (VECM)",
    family="timeseries",
    engine="python",
    outcome_types=["continuous"],
    predictor_types=["continuous"],
    min_sample_size=20,
    assumptions=[
        "Séries indexées par une colonne datetime régulière commune",
        "Fréquence constante déclarée (D, W, M, Q ou Y)",
        "Séries intégrées d'ordre 1 et cointégrées au rang fourni",
        "Rang de cointégration spécifié par l'utilisateur (non testé par run_vecm)",
        "Relation de long terme normalisée (beta[:coint_rank, :] = I)",
        "Résidus sans autocorrélation (Ljung-Box par équation)",
    ],
    reference_impl="statsmodels.tsa.vector_ar.vecm.VECM",
    r_reference="urca::ca.jo",
    phase=22,
    extra=None,
    default_params={"coint_rank": 1, "k_ar_diff": 1},
)


# ============================================================================
# Validation des paramètres et des données
# ============================================================================


def _validate_integer(value: Any, name: str, minimum: int) -> int:
    """Valide un entier (hors booléen) supérieur ou égal à ``minimum``."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise InvalidMethodInputError(
            f"Le paramètre '{name}' doit être un entier supérieur ou égal à "
            f"{minimum}."
        )
    integer = int(value)
    if integer < minimum:
        raise InvalidMethodInputError(
            f"Le paramètre '{name}' doit être supérieur ou égal à {minimum} "
            f"(valeur reçue : {integer})."
        )
    return integer


def _validate_endogenous_variables(
    variables: Any,
    time: str,
    minimum: int = 2,
) -> list[str]:
    """Valide la liste des variables endogènes d'un modèle multivarié."""
    if isinstance(variables, (str, bytes)) or not isinstance(variables, Sequence):
        raise InvalidMethodInputError(
            "Le paramètre 'variables' doit être une séquence de noms de "
            "colonnes numériques (au moins deux variables)."
        )
    variable_list = list(variables)
    if len(variable_list) < minimum:
        raise InvalidMethodInputError(
            f"Le modèle requiert au moins {minimum} variables endogènes "
            f"(reçu : {len(variable_list)})."
        )
    for variable in variable_list:
        if not isinstance(variable, str) or not variable.strip():
            raise InvalidMethodInputError(
                "Le paramètre 'variables' doit contenir des noms de colonnes "
                "non vides."
            )
    if len(set(variable_list)) != len(variable_list):
        raise InvalidMethodInputError(
            "Les noms de variables doivent être distincts."
        )
    if time in variable_list:
        raise InvalidMethodInputError(
            f"La colonne temporelle '{time}' ne peut pas être une variable "
            "endogène."
        )
    return variable_list


def _ensure_non_constant(frame: pd.DataFrame, variables: Sequence[str]) -> None:
    """Rejette toute variable endogène constante."""
    for variable in variables:
        if frame[variable].nunique(dropna=False) <= 1:
            raise InvalidMethodInputError(
                f"La variable '{variable}' est constante : le modèle "
                "multivarié n'est pas identifiable."
            )


def _ensure_full_rank_design(design: np.ndarray, context: str) -> None:
    """Rejette une matrice de régresseurs colinéaire (rang non plein)."""
    if not np.isfinite(design).all():
        raise InvalidMethodInputError(
            f"La matrice de conception du modèle {context} contient des "
            "valeurs non finies."
        )
    rank = int(np.linalg.matrix_rank(design))
    n_columns = int(design.shape[1])
    if rank < n_columns:
        raise InvalidMethodInputError(
            f"Colinéarité parfaite entre les régresseurs du modèle "
            f"{context} (rang {rank} pour {n_columns} colonnes) : les "
            "coefficients ne sont pas identifiables. Retirez les variables "
            "linéairement dépendantes."
        )


def _var_design(data: np.ndarray, max_lag: int) -> np.ndarray:
    """Construit la matrice de conception du VAR : constante et retards."""
    n_obs = data.shape[0]
    blocks = [np.ones((n_obs - max_lag, 1), dtype=float)]
    for lag in range(1, max_lag + 1):
        blocks.append(data[max_lag - lag : n_obs - lag, :])
    return np.column_stack(blocks)


def _vecm_design(data: np.ndarray, k_ar_diff: int) -> np.ndarray:
    """Construit la matrice de conception du VECM (niveaux et différences)."""
    n_obs = data.shape[0]
    start = k_ar_diff + 1
    n_eff = n_obs - start
    levels = data[start - 1 : n_obs - 1, :]
    blocks = [levels, np.ones((n_eff, 1), dtype=float)]
    differences = np.diff(data, axis=0)
    for lag in range(1, k_ar_diff + 1):
        blocks.append(differences[start - lag : n_obs - lag, :])
    return np.column_stack(blocks)


# ============================================================================
# Extraction des paramètres, stabilité et diagnostics
# ============================================================================


def _finite_float(value: Any, label: str) -> float:
    """Convertit une valeur en float fini ou lève une erreur explicite."""
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise InvalidMethodInputError(
            f"Valeur numérique invalide pour {label} : {value!r}."
        ) from exc
    if not math.isfinite(numeric):
        raise InvalidMethodInputError(
            f"Valeur non finie obtenue pour {label} : le résultat serait "
            "trompeur."
        )
    return numeric


def _extract_var_parameters(
    fit_result: Any,
    variables: Sequence[str],
    df_resid: int,
) -> tuple[
    dict[str, float],
    dict[str, float],
    dict[str, float],
    dict[str, tuple[float, float]],
]:
    """Extrait coefficients, erreurs standard, p-values et IC du VAR.

    Les p-values et intervalles de confiance reposent sur une loi de Student
    à ``df_resid`` degrés de liberté, comme ``vars::VAR`` (``coef(summary())``
    et ``confint()``), plutôt que sur l'approximation normale asymptotique.
    """
    from scipy import stats as scipy_stats

    params = fit_result.params
    bse = fit_result.bse
    critical = float(scipy_stats.t.ppf(1.0 - TIME_SERIES_ALPHA / 2.0, df_resid))

    estimates: dict[str, float] = {}
    standard_errors: dict[str, float] = {}
    p_values: dict[str, float] = {}
    confidence_intervals: dict[str, tuple[float, float]] = {}

    for equation in variables:
        for regressor in params.index:
            key = f"{equation}:{regressor}"
            estimate = _finite_float(
                params.loc[regressor, equation],
                f"coefficient '{key}'",
            )
            standard_error = _finite_float(
                bse.loc[regressor, equation],
                f"erreur standard '{key}'",
            )
            if standard_error <= 0.0:
                raise InvalidMethodInputError(
                    f"Erreur standard non strictement positive pour '{key}' : "
                    "le modèle VAR est dégénéré."
                )
            t_value = estimate / standard_error
            p_value = float(2.0 * scipy_stats.t.sf(abs(t_value), df_resid))
            estimates[key] = estimate
            standard_errors[key] = standard_error
            p_values[key] = p_value
            confidence_intervals[key] = (
                estimate - critical * standard_error,
                estimate + critical * standard_error,
            )
    return estimates, standard_errors, p_values, confidence_intervals


def _store_matrix_coefficients(
    estimates: dict[str, float],
    standard_errors: dict[str, float],
    p_values: dict[str, float],
    confidence_intervals: dict[str, tuple[float, float]],
    values: np.ndarray,
    key_factory: Any,
    label: str,
    stderr: np.ndarray | None = None,
    pvalues: np.ndarray | None = None,
    conf_int: np.ndarray | None = None,
) -> None:
    """Ajoute des coefficients matriciels aux dictionnaires de résultats."""
    array = np.asarray(values, dtype=float)
    for index in np.ndindex(array.shape):
        key = key_factory(*index)
        value = _finite_float(array[index], f"{label} '{key}'")
        estimates[key] = value
        if stderr is not None and pvalues is not None and conf_int is not None:
            se = _finite_float(stderr[index], f"erreur standard '{key}'")
            p_value = _finite_float(pvalues[index], f"p-value '{key}'")
            lower = _finite_float(
                conf_int[index]["lower"], f"borne inférieure '{key}'"
            )
            upper = _finite_float(
                conf_int[index]["upper"], f"borne supérieure '{key}'"
            )
            standard_errors[key] = se
            p_values[key] = p_value
            confidence_intervals[key] = (lower, upper)


def _ljung_box_per_equation(
    residuals: np.ndarray,
    variables: Sequence[str],
    model_df: int,
) -> tuple[dict[str, dict[str, Any]], list[Any], int]:
    """Calcule le test de Ljung-Box des résidus de chaque équation.

    Le nombre de décalages suit la règle ``min(10, n // 5)`` et est augmenté
    au-delà de ``model_df`` si nécessaire pour que les degrés de liberté du
    test restent strictement positifs.
    """
    from statsmodels.stats.diagnostic import acorr_ljungbox

    n_eff = int(residuals.shape[0])
    lags = min(LJUNG_BOX_MAX_LAGS, max(1, n_eff // 5))
    if lags <= model_df:
        lags = model_df + 1
    if lags > n_eff - 1:
        raise InvalidMethodInputError(
            "Observations insuffisantes pour le diagnostic de Ljung-Box des "
            f"résidus : {n_eff} résidus pour {lags} décalages requis "
            f"(paramètres retardés par équation : {model_df}). Augmentez la "
            "taille de l'échantillon ou réduisez l'ordre du modèle."
        )

    results: dict[str, dict[str, Any]] = {}
    diagnostics: list[Any] = []
    for index, variable in enumerate(variables):
        series = np.asarray(residuals[:, index], dtype=float)
        if not np.isfinite(series).all():
            raise InvalidMethodInputError(
                f"Les résidus de l'équation '{variable}' contiennent des "
                "valeurs non finies."
            )
        table = acorr_ljungbox(
            series,
            lags=[lags],
            model_df=model_df,
            return_df=True,
        )
        statistic = _finite_float(
            table["lb_stat"].iloc[0],
            f"statistique de Ljung-Box '{variable}'",
        )
        p_value = _finite_float(
            table["lb_pvalue"].iloc[0],
            f"p-value de Ljung-Box '{variable}'",
        )
        results[variable] = {
            "statistic": statistic,
            "p_value": p_value,
            "lags": int(lags),
            "model_df": int(model_df),
            "alpha": TIME_SERIES_ALPHA,
        }
        diagnostics.extend(
            check_residual_autocorrelation(
                statistic=statistic,
                p_value=p_value,
                lags=lags,
                model_df=model_df,
                alpha=TIME_SERIES_ALPHA,
                variable=variable,
            )
        )
    return results, diagnostics, lags


def _whiteness_test(fit_result: Any, lags: int) -> dict[str, Any]:
    """Expose le test de Portmanteau multivarié de blancheur des résidus."""
    result = fit_result.test_whiteness(nlags=lags)
    return {
        "method": "portmanteau",
        "statistic": _finite_float(
            result.test_statistic, "statistique de Portmanteau"
        ),
        "p_value": _finite_float(result.pvalue, "p-value de Portmanteau"),
        "df": int(result.df),
        "lags": int(lags),
        "alpha": TIME_SERIES_ALPHA,
    }


def _irf_tables(
    irf_analysis: Any,
    variables: Sequence[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Met en forme les IRF non orthogonalisées et orthogonalisées.

    Les tableaux statsmodels sont indexés ``[horizon, réponse, impulsion]`` ;
    chaque ligne retournée explicite ces trois champs.
    """
    non_orth = np.asarray(irf_analysis.irfs, dtype=float)
    orth = np.asarray(irf_analysis.orth_irfs, dtype=float)
    n_periods_plus_one = IRF_PERIODS + 1
    n_vars = len(variables)
    if non_orth.shape != (n_periods_plus_one, n_vars, n_vars) or orth.shape != (
        n_periods_plus_one,
        n_vars,
        n_vars,
    ):
        raise InvalidMethodInputError(
            "Dimensions inattendues des fonctions de réponse impulsionnelle "
            f"({non_orth.shape} / {orth.shape})."
        )
    non_orth_rows: list[dict[str, Any]] = []
    orth_rows: list[dict[str, Any]] = []
    for horizon in range(n_periods_plus_one):
        for impulse_index, impulse in enumerate(variables):
            for response_index, response in enumerate(variables):
                non_orth_rows.append(
                    {
                        "horizon": horizon,
                        "impulse": impulse,
                        "response": response,
                        "value": _finite_float(
                            non_orth[horizon, response_index, impulse_index],
                            "réponse impulsionnelle",
                        ),
                    }
                )
                orth_rows.append(
                    {
                        "horizon": horizon,
                        "impulse": impulse,
                        "response": response,
                        "value": _finite_float(
                            orth[horizon, response_index, impulse_index],
                            "réponse impulsionnelle orthogonalisée",
                        ),
                    }
                )
    return non_orth_rows, orth_rows


def _covariance_as_dict(
    covariance: np.ndarray,
    variables: Sequence[str],
) -> dict[str, dict[str, float]]:
    """Convertit une matrice de covariance en dictionnaire imbriqué."""
    array = np.asarray(covariance, dtype=float)
    if array.shape != (len(variables), len(variables)):
        raise InvalidMethodInputError(
            f"Dimensions inattendues de la covariance des résidus : "
            f"{array.shape}."
        )
    return {
        row_variable: {
            column_variable: _finite_float(
                array[row_index, column_index],
                f"covariance ({row_variable}, {column_variable})",
            )
            for column_index, column_variable in enumerate(variables)
        }
        for row_index, row_variable in enumerate(variables)
    }


# ============================================================================
# Génération de code reproductible
# ============================================================================


def _generate_var_code(params: dict[str, Any]) -> str:
    """Génère un script Python autonome pour un modèle VAR ajusté."""
    time = str(params.get("time", "date"))
    raw_variables = params.get("variables")
    if isinstance(raw_variables, (str, bytes)) or not isinstance(
        raw_variables, Sequence
    ):
        raise TypeError(
            "Le paramètre 'variables' doit être une liste d'au moins deux "
            "noms de colonnes pour le VAR."
        )
    variables = [str(variable) for variable in raw_variables]
    if len(variables) < 2:
        raise ValueError(
            "Le paramètre 'variables' doit contenir au moins deux variables "
            "pour le VAR."
        )
    if len(set(variables)) != len(variables):
        raise ValueError("Les variables du VAR doivent être distinctes.")
    raw_max_lag = params.get("max_lag", 1)
    if (
        isinstance(raw_max_lag, bool)
        or not isinstance(raw_max_lag, (int, np.integer))
        or int(raw_max_lag) < 1
    ):
        raise ValueError(
            "Le paramètre 'max_lag' doit être un entier supérieur ou égal à 1."
        )
    max_lag = int(raw_max_lag)

    variables_literal = repr(variables)
    return f'''import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.vector_ar.var_model import VAR

# 1. Chargement et mise en forme des séries multivariées
df = pd.read_csv("donnees.csv")
df["{time}"] = pd.to_datetime(df["{time}"])
variables = {variables_literal}
df = df.dropna(subset=["{time}", *variables]).sort_values("{time}")
index = pd.DatetimeIndex(df["{time}"])
inferred = pd.infer_freq(index)
if inferred is not None:
    index = pd.DatetimeIndex(index, freq=inferred)
data = pd.DataFrame(
    df[variables].to_numpy(dtype=float),
    index=index,
    columns=variables,
)

# 2. Ajustement du VAR par OLS équation par équation
fit = VAR(data).fit({max_lag})
print("Modèle VAR ajusté.")
print("Paramètres estimés :")
print(fit.params)
print("Erreurs standard :")
print(fit.bse)
n_parameters = int(fit.params.size)
aic = -2.0 * fit.llf + 2.0 * n_parameters
bic = -2.0 * fit.llf + np.log(fit.nobs) * n_parameters
print(
    f"log-vraisemblance = {{fit.llf:.6f}}, AIC = {{aic:.6f}}, "
    f"BIC = {{bic:.6f}}"
)

# 3. Diagnostics des résidus (Ljung-Box par équation, Portmanteau global)
residuals = np.asarray(fit.resid, dtype=float)
n_eff = residuals.shape[0]
k = len(variables)
model_df = k * {max_lag}
lags = min({LJUNG_BOX_MAX_LAGS}, max(1, n_eff // 5))
if lags <= model_df:
    lags = model_df + 1
for index_variable, name in enumerate(variables):
    table = acorr_ljungbox(
        residuals[:, index_variable],
        lags=[lags],
        model_df=model_df,
        return_df=True,
    )
    print(f"Ljung-Box {{name}} :", table.to_dict("records"))
whiteness = fit.test_whiteness(nlags=lags)
print(
    "Portmanteau :",
    whiteness.test_statistic,
    whiteness.pvalue,
    whiteness.df,
)

# 4. Réponses impulsionnelles (non orthogonalisées et Cholesky)
irf_analysis = fit.irf({IRF_PERIODS})
print("IRF non orthogonalisées :", np.asarray(irf_analysis.irfs).shape)
print("IRF orthogonalisées :", np.asarray(irf_analysis.orth_irfs).shape)
'''


def _generate_vecm_code(params: dict[str, Any]) -> str:
    """Génère un script Python autonome pour un modèle VECM ajusté."""
    time = str(params.get("time", "date"))
    raw_variables = params.get("variables")
    if isinstance(raw_variables, (str, bytes)) or not isinstance(
        raw_variables, Sequence
    ):
        raise TypeError(
            "Le paramètre 'variables' doit être une liste d'au moins deux "
            "noms de colonnes pour le VECM."
        )
    variables = [str(variable) for variable in raw_variables]
    if len(variables) < 2:
        raise ValueError(
            "Le paramètre 'variables' doit contenir au moins deux variables "
            "pour le VECM."
        )
    if len(set(variables)) != len(variables):
        raise ValueError("Les variables du VECM doivent être distinctes.")
    raw_rank = params.get("coint_rank", 1)
    if (
        isinstance(raw_rank, bool)
        or not isinstance(raw_rank, (int, np.integer))
        or int(raw_rank) < 1
    ):
        raise ValueError(
            "Le paramètre 'coint_rank' doit être un entier supérieur ou égal "
            "à 1."
        )
    coint_rank = int(raw_rank)
    if coint_rank >= len(variables):
        raise ValueError(
            "Le paramètre 'coint_rank' doit être strictement inférieur au "
            "nombre de variables."
        )
    raw_k_ar_diff = params.get("k_ar_diff", 1)
    if (
        isinstance(raw_k_ar_diff, bool)
        or not isinstance(raw_k_ar_diff, (int, np.integer))
        or int(raw_k_ar_diff) < 0
    ):
        raise ValueError(
            "Le paramètre 'k_ar_diff' doit être un entier supérieur ou égal "
            "à 0."
        )
    k_ar_diff = int(raw_k_ar_diff)

    variables_literal = repr(variables)
    return f'''import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.vector_ar.vecm import VECM

# 1. Chargement et mise en forme des séries multivariées
df = pd.read_csv("donnees.csv")
df["{time}"] = pd.to_datetime(df["{time}"])
variables = {variables_literal}
df = df.dropna(subset=["{time}", *variables]).sort_values("{time}")
data = df[variables].to_numpy(dtype=float)

# 2. Ajustement du VECM (rang de cointégration fourni par l'utilisateur)
fit = VECM(
    data,
    k_ar_diff={k_ar_diff},
    coint_rank={coint_rank},
    deterministic={VECM_DETERMINISTIC!r},
).fit()
print("Modèle VECM ajusté.")
print("alpha :")
print(fit.alpha)
print("beta :")
print(fit.beta)
print("gamma :")
print(fit.gamma)
print("termes déterministes :")
print(fit.det_coef)
print(f"log-vraisemblance = {{fit.llf:.6f}}")

# 3. Diagnostics des résidus (Ljung-Box par équation, Portmanteau global)
residuals = np.asarray(fit.resid, dtype=float)
n_eff = residuals.shape[0]
k = len(variables)
model_df = {coint_rank} + k * {k_ar_diff}
lags = min({LJUNG_BOX_MAX_LAGS}, max(1, n_eff // 5))
if lags <= model_df:
    lags = model_df + 1
for index_variable, name in enumerate(variables):
    table = acorr_ljungbox(
        residuals[:, index_variable],
        lags=[lags],
        model_df=model_df,
        return_df=True,
    )
    print(f"Ljung-Box {{name}} :", table.to_dict("records"))
whiteness = fit.test_whiteness(nlags=lags)
print(
    "Portmanteau :",
    whiteness.test_statistic,
    whiteness.pvalue,
    whiteness.df,
)

# 4. Réponses impulsionnelles (non orthogonalisées et Cholesky)
irf_analysis = fit.irf({IRF_PERIODS})
print("IRF non orthogonalisées :", np.asarray(irf_analysis.irfs).shape)
print("IRF orthogonalisées :", np.asarray(irf_analysis.orth_irfs).shape)
'''


# ============================================================================
# Point d'entrée public : VAR
# ============================================================================


def run_var(
    df: pd.DataFrame,
    time: str,
    variables: Sequence[str],
    max_lag: int,
) -> AnalysisResult:
    """Ajuste un modèle VAR sur plusieurs séries temporelles alignées.

    Args:
        df: DataFrame contenant les données.
        time: Nom de la colonne temporelle (datetime régulier).
        variables: Noms des colonnes numériques endogènes (au moins deux).
        max_lag: Décalage maximal commun à toutes les équations (entier >= 1).

    Returns:
        ``AnalysisResult`` contenant, pour chaque coefficient
        ``equation:regresseur`` (ex. ``effect:L1.cause``), l'estimation,
        l'erreur standard, la p-value et l'intervalle de confiance de Student ;
        les critères d'information, la covariance des résidus, les racines de
        la matrice compagnon, les tests de Ljung-Box par équation, le test de
        Portmanteau global, et les fonctions de réponse impulsionnelle dans
        ``model_metrics["tables"]["irf"]`` et
        ``model_metrics["tables"]["irf_orthogonalized"]``.

    Raises:
        DependencyMissingError: Si statsmodels n'est pas installé.
        InvalidMethodInputError: Si la convention temporelle, les paramètres,
            l'identifiabilité ou l'échantillon ne sont pas valides.
    """
    try:
        import statsmodels
        from statsmodels.tsa.vector_ar.var_model import VAR
    except ImportError as exc:
        raise DependencyMissingError("statsmodels") from exc

    variable_list = _validate_endogenous_variables(variables, time)
    max_lag_int = _validate_integer(max_lag, "max_lag", minimum=1)

    validated: ValidatedMultivariateTimeSeries = (
        validate_multivariate_timeseries(df, time, variable_list)
    )
    frame = validated.frame
    n_vars = len(variable_list)
    n_obs = len(frame)
    if n_obs < VAR_SPEC.min_sample_size:
        raise InvalidMethodInputError(
            f"Observations insuffisantes pour le VAR : {n_obs} "
            f"(minimum requis : {VAR_SPEC.min_sample_size})."
        )
    _ensure_non_constant(frame, variable_list)

    n_params_per_equation = n_vars * max_lag_int + 1
    n_effective = n_obs - max_lag_int
    if n_effective <= n_params_per_equation:
        raise InvalidMethodInputError(
            f"Observations insuffisantes pour un VAR({max_lag_int}) à "
            f"{n_vars} variables : {n_obs} observations, {n_effective} "
            "observations effectives pour "
            f"{n_params_per_equation} paramètres par équation. Augmentez la "
            "taille de l'échantillon ou réduisez max_lag."
        )

    data_array = frame[variable_list].to_numpy(dtype=float)
    _ensure_full_rank_design(
        _var_design(data_array, max_lag_int),
        f"VAR({max_lag_int})",
    )

    data = pd.DataFrame(
        data_array,
        index=pd.DatetimeIndex(frame.index, freq=validated.raw_frequency),
        columns=variable_list,
    )
    try:
        fit_result = VAR(data).fit(max_lag_int)
    except (
        ValueError,
        TypeError,
        np.linalg.LinAlgError,
        ZeroDivisionError,
    ) as exc:
        raise InvalidMethodInputError(
            f"Le modèle VAR({max_lag_int}) n'a pas pu être estimé : {exc}"
        ) from exc

    estimates, standard_errors, p_values, confidence_intervals = (
        _extract_var_parameters(
            fit_result,
            variable_list,
            int(fit_result.df_resid),
        )
    )

    n_parameters = int(fit_result.params.size)
    log_likelihood = _finite_float(fit_result.llf, "log-vraisemblance")
    aic = -2.0 * log_likelihood + 2.0 * n_parameters
    bic = -2.0 * log_likelihood + math.log(int(fit_result.nobs)) * n_parameters
    hqic = (
        -2.0 * log_likelihood
        + 2.0 * math.log(math.log(int(fit_result.nobs))) * n_parameters
    )

    residuals = np.asarray(fit_result.resid, dtype=float)
    model_df = n_vars * max_lag_int
    ljung_box, residual_diagnostics, lags = _ljung_box_per_equation(
        residuals,
        variable_list,
        model_df,
    )
    whiteness = _whiteness_test(fit_result, lags)

    # Racines de la matrice compagnon (à l'intérieur du cercle unité si le
    # VAR est stable) : statsmodels expose les racines inverses.
    inverse_roots = np.asarray(fit_result.roots, dtype=complex)
    if not np.isfinite(inverse_roots.real).all() or not np.isfinite(
        inverse_roots.imag
    ).all():
        raise InvalidMethodInputError(
            "Les racines du VAR estimé ne sont pas finies."
        )
    companion_roots = 1.0 / inverse_roots
    order = np.argsort(-np.abs(companion_roots))
    companion_roots = companion_roots[order]
    root_rows: list[dict[str, float]] = [
        {
            "real": float(root.real),
            "imag": float(root.imag),
            "modulus": float(abs(root)),
        }
        for root in companion_roots
    ]
    stable = bool(fit_result.is_stable())
    diagnostics = [
        *residual_diagnostics,
        *check_var_stability(
            is_stable=stable,
            roots_modulus=[row["modulus"] for row in root_rows],
            variables=variable_list,
        ),
    ]

    irf_analysis = fit_result.irf(IRF_PERIODS)
    irf_rows, irf_orth_rows = _irf_tables(irf_analysis, variable_list)

    covariance = _covariance_as_dict(
        np.asarray(fit_result.sigma_u, dtype=float),
        variable_list,
    )

    execution_log = [
        (
            f"Séries temporelles validées : {n_obs} observations, "
            f"{n_vars} variables, fréquence {validated.frequency}."
        ),
        (
            f"Modèle VAR({max_lag_int}) ajusté par OLS équation par équation : "
            f"n_obs_effectif={int(fit_result.nobs)}, "
            f"n_parametres={n_parameters}, "
            f"log-vraisemblance={log_likelihood:.6f}, "
            f"AIC={aic:.6f}, BIC={bic:.6f}."
        ),
        (
            "Stabilité du VAR : "
            + (
                "stable (toutes les racines de la matrice compagnon ont un "
                "module strictement inférieur à 1)."
                if stable
                else "INSTABLE (au moins une racine de module >= 1)."
            )
            + " Modules des racines : "
            + ", ".join(f"{row['modulus']:.6f}" for row in root_rows)
            + "."
        ),
        (
            "Diagnostic de Ljung-Box des résidus par équation : "
            + ", ".join(
                f"{variable} Q={ljung_box[variable]['statistic']:.6f} "
                f"p={ljung_box[variable]['p_value']:.6f}"
                for variable in variable_list
            )
            + f" (lags={lags}, model_df={model_df})."
        ),
        (
            "Test de Portmanteau multivarié : "
            f"statistique={whiteness['statistic']:.6f}, "
            f"p-value={whiteness['p_value']:.6f}, df={whiteness['df']}."
        ),
        (
            f"Fonctions de réponse impulsionnelle calculées sur "
            f"{IRF_PERIODS} périodes (non orthogonalisées et orthogonalisées "
            f"par Cholesky dans l'ordre {variable_list})."
        ),
    ]

    model_metrics: dict[str, Any] = {
        "method_family": VAR_SPEC.family,
        "model": "var",
        "variables": list(variable_list),
        "n_variables": n_vars,
        "max_lag": max_lag_int,
        "deterministic": "const",
        "n_obs_total": n_obs,
        "n_obs_used": int(fit_result.nobs),
        "n_obs_dropped": validated.n_obs_dropped,
        "frequency": validated.frequency,
        "raw_frequency": validated.raw_frequency,
        "n_parameters": n_parameters,
        "n_parameters_per_equation": n_params_per_equation,
        "log_likelihood": log_likelihood,
        "aic": aic,
        "bic": bic,
        "hqic": hqic,
        "residual_covariance": covariance,
        "roots": root_rows,
        "stable": stable,
        "ljung_box": ljung_box,
        "whiteness": whiteness,
        "irf_periods": IRF_PERIODS,
        "irf_orthogonalization": {
            "method": "cholesky",
            "variable_order": list(variable_list),
        },
        "tables": {
            "irf": irf_rows,
            "irf_orthogonalized": irf_orth_rows,
        },
    }

    variables_meta: dict[str, Any] = {time: {"role": "time"}}
    for variable in variable_list:
        variables_meta[variable] = {"role": "endog"}

    generated_code = _generate_var_code(
        {
            "time": time,
            "variables": list(variable_list),
            "max_lag": max_lag_int,
        }
    )

    return AnalysisResult(
        method=VAR_SPEC.method_id,
        dataset_id="",
        variables=variables_meta,
        sample_size=n_obs,
        preprocessing=list(validated.preprocessing),
        estimates=estimates,
        standard_errors=standard_errors,
        confidence_intervals=confidence_intervals,
        p_values=p_values,
        model_metrics=model_metrics,
        diagnostics=diagnostics,
        warnings=[],
        assumptions_checked=list(VAR_SPEC.assumptions),
        generated_code=generated_code,
        execution_log=execution_log,
        software_versions={
            "statsmodels": statsmodels.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    )


# ============================================================================
# Point d'entrée public : VECM
# ============================================================================


def _vecm_stability_metrics(
    fit_result: Any,
    coint_rank: int,
    n_vars: int,
) -> dict[str, Any]:
    """Calcule les racines de la matrice compagnon du VECM.

    La représentation VAR en niveaux ``var_rep`` (coefficients des retards de
    ``y``) fournit la matrice compagnon. Un VECM de rang ``r`` sur ``k``
    variables doit présenter ``k - r`` racines unitaires.
    """
    var_rep = np.asarray(fit_result.var_rep, dtype=float)
    if var_rep.ndim != 3 or var_rep.shape[1:] != (n_vars, n_vars):
        raise InvalidMethodInputError(
            f"Dimensions inattendues de la représentation VAR du VECM : "
            f"{var_rep.shape}."
        )
    k_ar = int(var_rep.shape[0])
    size = n_vars * k_ar
    companion = np.zeros((size, size), dtype=float)
    companion[:n_vars, :] = np.hstack([var_rep[index] for index in range(k_ar)])
    if k_ar > 1:
        companion[n_vars:, :-n_vars] = np.eye(n_vars * (k_ar - 1))
    eigenvalues = np.linalg.eigvals(companion)
    if not np.isfinite(eigenvalues.real).all() or not np.isfinite(
        eigenvalues.imag
    ).all():
        raise InvalidMethodInputError(
            "Les racines de la matrice compagnon du VECM ne sont pas finies."
        )
    order = np.argsort(-np.abs(eigenvalues))
    eigenvalues = eigenvalues[order]
    root_rows: list[dict[str, Any]] = []
    unit_roots = 0
    explosive_roots = 0
    for eigenvalue in eigenvalues:
        modulus = float(abs(eigenvalue))
        is_unit_root = bool(
            abs(modulus - 1.0) <= VECM_UNIT_ROOT_TOLERANCE
        )
        if is_unit_root:
            unit_roots += 1
        if modulus > 1.0 + VECM_UNIT_ROOT_TOLERANCE:
            explosive_roots += 1
        root_rows.append(
            {
                "real": float(eigenvalue.real),
                "imag": float(eigenvalue.imag),
                "modulus": modulus,
                "is_unit_root": is_unit_root,
            }
        )
    expected_unit_roots = n_vars - coint_rank
    stable = bool(
        unit_roots == expected_unit_roots and explosive_roots == 0
    )
    return {
        "roots": root_rows,
        "n_unit_roots": unit_roots,
        "expected_unit_roots": expected_unit_roots,
        "n_explosive_roots": explosive_roots,
        "unit_root_tolerance": VECM_UNIT_ROOT_TOLERANCE,
        "stable": stable,
    }


def run_vecm(
    df: pd.DataFrame,
    time: str,
    variables: Sequence[str],
    coint_rank: int,
    k_ar_diff: int,
) -> AnalysisResult:
    """Ajuste un modèle VECM sur plusieurs séries cointégrées.

    Args:
        df: DataFrame contenant les données.
        time: Nom de la colonne temporelle (datetime régulier).
        variables: Noms des colonnes numériques endogènes (au moins deux).
        coint_rank: Rang de cointégration (entier vérifiant
            ``1 <= coint_rank < nombre de variables``), fourni par
            l'utilisateur et non testé par cette fonction.
        k_ar_diff: Nombre de décalages en différences dans le VECM
            (entier >= 0).

    Returns:
        ``AnalysisResult`` contenant les matrices ``alpha`` (chargements),
        ``beta`` (relations de cointégration normalisées telles que
        ``beta[:coint_rank, :] = I``), ``gamma`` (dynamique de court terme) et
        ``det_coef`` (constante non restreinte hors relation de cointégration).
        Les erreurs standard, p-values et intervalles de confiance
        asymptotiques (normaux) sont fournis pour ``alpha``, ``gamma`` et
        ``det_coef`` ; ``beta`` est normalisé et son inférence asymptotique
        n'est pas standard, seules ses estimations sont rapportées. Les
        fonctions de réponse impulsionnelle figurent dans
        ``model_metrics["tables"]["irf"]`` et
        ``model_metrics["tables"]["irf_orthogonalized"]``.

    Raises:
        DependencyMissingError: Si statsmodels n'est pas installé.
        InvalidMethodInputError: Si la convention temporelle, les paramètres,
            l'identifiabilité ou l'échantillon ne sont pas valides.
    """
    try:
        import statsmodels
        from statsmodels.tsa.vector_ar.vecm import VECM
    except ImportError as exc:
        raise DependencyMissingError("statsmodels") from exc

    variable_list = _validate_endogenous_variables(variables, time)
    coint_rank_int = _validate_integer(coint_rank, "coint_rank", minimum=1)
    k_ar_diff_int = _validate_integer(k_ar_diff, "k_ar_diff", minimum=0)
    n_vars = len(variable_list)
    if coint_rank_int >= n_vars:
        raise InvalidMethodInputError(
            "Le paramètre 'coint_rank' doit être strictement inférieur au "
            f"nombre de variables ({n_vars}) pour un VECM avec "
            f"cointégration partielle (reçu : {coint_rank_int})."
        )

    validated: ValidatedMultivariateTimeSeries = (
        validate_multivariate_timeseries(df, time, variable_list)
    )
    frame = validated.frame
    n_obs = len(frame)
    if n_obs < VECM_SPEC.min_sample_size:
        raise InvalidMethodInputError(
            f"Observations insuffisantes pour le VECM : {n_obs} "
            f"(minimum requis : {VECM_SPEC.min_sample_size})."
        )
    _ensure_non_constant(frame, variable_list)

    n_effective = n_obs - (k_ar_diff_int + 1)
    n_design_columns = n_vars * (k_ar_diff_int + 1) + 1
    if n_effective <= n_design_columns:
        raise InvalidMethodInputError(
            f"Observations insuffisantes pour un VECM(k_ar_diff="
            f"{k_ar_diff_int}) à {n_vars} variables : {n_obs} observations, "
            f"{n_effective} observations effectives pour "
            f"{n_design_columns} régresseurs. Augmentez la taille de "
            "l'échantillon ou réduisez k_ar_diff."
        )

    data = frame[variable_list].to_numpy(dtype=float)
    _ensure_full_rank_design(
        _vecm_design(data, k_ar_diff_int),
        f"VECM(k_ar_diff={k_ar_diff_int})",
    )

    try:
        fit_result = VECM(
            data,
            k_ar_diff=k_ar_diff_int,
            coint_rank=coint_rank_int,
            deterministic=VECM_DETERMINISTIC,
        ).fit()
    except (
        ValueError,
        TypeError,
        np.linalg.LinAlgError,
        ZeroDivisionError,
    ) as exc:
        raise InvalidMethodInputError(
            "Le modèle VECM n'a pas pu être estimé avec ces paramètres : "
            f"{exc}"
        ) from exc

    estimates: dict[str, float] = {}
    standard_errors: dict[str, float] = {}
    p_values: dict[str, float] = {}
    confidence_intervals: dict[str, tuple[float, float]] = {}

    # alpha : k x r, coefficients de chargement par équation.
    _store_matrix_coefficients(
        estimates,
        standard_errors,
        p_values,
        confidence_intervals,
        np.asarray(fit_result.alpha, dtype=float),
        lambda row, column: (
            f"alpha:{variable_list[row]}:ect{column + 1}"
        ),
        "alpha",
        stderr=np.asarray(fit_result.stderr_alpha, dtype=float),
        pvalues=np.asarray(fit_result.pvalues_alpha, dtype=float),
        conf_int=np.asarray(
            fit_result.conf_int_alpha(TIME_SERIES_ALPHA)
        ),
    )

    # beta : k x r, relation de long terme normalisée (estimations seules).
    _store_matrix_coefficients(
        estimates,
        standard_errors,
        p_values,
        confidence_intervals,
        np.asarray(fit_result.beta, dtype=float),
        lambda row, column: (
            f"beta:{variable_list[row]}:ect{column + 1}"
        ),
        "beta",
    )

    # gamma : k x (k * k_ar_diff), dynamique de court terme.
    gamma = np.asarray(fit_result.gamma, dtype=float)
    if gamma.size > 0:
        _store_matrix_coefficients(
            estimates,
            standard_errors,
            p_values,
            confidence_intervals,
            gamma,
            lambda row, column: (
                f"gamma:{variable_list[row]}:L{column // n_vars + 1}."
                f"{variable_list[column % n_vars]}"
            ),
            "gamma",
            stderr=np.asarray(fit_result.stderr_gamma, dtype=float),
            pvalues=np.asarray(fit_result.pvalues_gamma, dtype=float),
            conf_int=np.asarray(
                fit_result.conf_int_gamma(TIME_SERIES_ALPHA)
            ),
        )

    # det_coef : termes déterministes hors relation de cointégration.
    det_coef = np.asarray(fit_result.det_coef, dtype=float)
    n_det = int(det_coef.shape[1]) if det_coef.ndim == 2 else 0
    if det_coef.size > 0:
        _store_matrix_coefficients(
            estimates,
            standard_errors,
            p_values,
            confidence_intervals,
            det_coef,
            lambda row, column, n_det=n_det: (
                f"det:{variable_list[row]}:"
                + ("const" if n_det == 1 else f"terme{column + 1}")
            ),
            "det_coef",
            stderr=np.asarray(fit_result.stderr_det_coef, dtype=float),
            pvalues=np.asarray(fit_result.pvalues_det_coef, dtype=float),
            conf_int=np.asarray(
                fit_result.conf_int_det_coef(TIME_SERIES_ALPHA)
            ),
        )

    # Les termes déterministes à l'intérieur de la relation de cointégration
    # sont absents avec deterministic="co" ; on refuse un résultat inattendu.
    det_coint = np.asarray(fit_result.det_coef_coint, dtype=float)
    if det_coint.size > 0:
        raise InvalidMethodInputError(
            "Termes déterministes dans la relation de cointégration "
            "inattendus pour la spécification 'co'."
        )

    log_likelihood = _finite_float(fit_result.llf, "log-vraisemblance")

    residuals = np.asarray(fit_result.resid, dtype=float)
    if residuals.ndim != 2 or residuals.shape[1] != n_vars:
        raise InvalidMethodInputError(
            f"Dimensions inattendues des résidus du VECM : {residuals.shape}."
        )
    model_df = coint_rank_int + n_vars * k_ar_diff_int
    ljung_box, residual_diagnostics, lags = _ljung_box_per_equation(
        residuals,
        variable_list,
        model_df,
    )
    whiteness = _whiteness_test(fit_result, lags)

    stability = _vecm_stability_metrics(
        fit_result,
        coint_rank_int,
        n_vars,
    )
    diagnostics = [
        *residual_diagnostics,
        *check_vecm_stability(
            n_unit_roots=int(stability["n_unit_roots"]),
            expected_unit_roots=int(stability["expected_unit_roots"]),
            n_explosive_roots=int(stability["n_explosive_roots"]),
            roots_modulus=[
                float(row["modulus"]) for row in stability["roots"]
            ],
            tolerance=VECM_UNIT_ROOT_TOLERANCE,
        ),
    ]

    irf_analysis = fit_result.irf(IRF_PERIODS)
    irf_rows, irf_orth_rows = _irf_tables(irf_analysis, variable_list)

    warnings_list = [
        (
            "Le rang de cointégration (coint_rank="
            f"{coint_rank_int}) est fourni par l'utilisateur et n'est pas "
            "testé par run_vecm. Vérifiez-le au préalable avec "
            "run_cointegration_test (Johansen) et l'ordre d'intégration des "
            "séries."
        ),
        (
            "Les coefficients beta sont normalisés (beta[:coint_rank, :] = I) "
            "et leur loi asymptotique dépend de cette normalisation : "
            "aucune erreur standard ni p-value n'est rapportée pour beta. "
            "L'inférence sur alpha, gamma et les termes déterministes est "
            "asymptotique (loi normale)."
        ),
    ]

    execution_log = [
        (
            f"Séries temporelles validées : {n_obs} observations, "
            f"{n_vars} variables, fréquence {validated.frequency}."
        ),
        (
            f"Modèle VECM(coint_rank={coint_rank_int}, "
            f"k_ar_diff={k_ar_diff_int}, deterministic='{VECM_DETERMINISTIC}') "
            f"ajusté par régression de rang réduit : "
            f"n_eff={int(fit_result.nobs)}, "
            f"log-vraisemblance={log_likelihood:.6f}."
        ),
        (
            "Stabilité du VECM : "
            f"{stability['n_unit_roots']} racine(s) unitaire(s) détectée(s) "
            f"contre {stability['expected_unit_roots']} attendue(s) "
            f"(k - coint_rank), {stability['n_explosive_roots']} racine(s) "
            "explosive(s) (module > 1 + tolérance "
            f"{VECM_UNIT_ROOT_TOLERANCE}). Statut : "
            + ("conforme." if stability["stable"] else "NON CONFORME.")
        ),
        (
            "Diagnostic de Ljung-Box des résidus par équation : "
            + ", ".join(
                f"{variable} Q={ljung_box[variable]['statistic']:.6f} "
                f"p={ljung_box[variable]['p_value']:.6f}"
                for variable in variable_list
            )
            + f" (lags={lags}, model_df={model_df})."
        ),
        (
            "Test de Portmanteau multivarié : "
            f"statistique={whiteness['statistic']:.6f}, "
            f"p-value={whiteness['p_value']:.6f}, df={whiteness['df']}."
        ),
        (
            f"Fonctions de réponse impulsionnelle calculées sur "
            f"{IRF_PERIODS} périodes (non orthogonalisées et orthogonalisées "
            f"par Cholesky dans l'ordre {variable_list})."
        ),
    ]

    model_metrics: dict[str, Any] = {
        "method_family": VECM_SPEC.family,
        "model": "vecm",
        "variables": list(variable_list),
        "n_variables": n_vars,
        "coint_rank": coint_rank_int,
        "k_ar_diff": k_ar_diff_int,
        "k_ar": k_ar_diff_int + 1,
        "deterministic": VECM_DETERMINISTIC,
        "beta_normalization": "beta[:coint_rank, :] = I",
        "beta_inference_note": (
            "Les coefficients beta normalisés ne sont rapportés qu'en "
            "estimation : leur loi asymptotique est non standard (mélange "
            "normale) et dépend de la normalisation."
        ),
        "n_obs_total": n_obs,
        "n_obs_used": int(fit_result.nobs),
        "n_obs_dropped": validated.n_obs_dropped,
        "frequency": validated.frequency,
        "raw_frequency": validated.raw_frequency,
        "log_likelihood": log_likelihood,
        "residual_covariance": _covariance_as_dict(
            np.asarray(fit_result.sigma_u, dtype=float),
            variable_list,
        ),
        "roots": stability["roots"],
        "n_unit_roots": stability["n_unit_roots"],
        "expected_unit_roots": stability["expected_unit_roots"],
        "n_explosive_roots": stability["n_explosive_roots"],
        "unit_root_tolerance": stability["unit_root_tolerance"],
        "stable": stability["stable"],
        "ljung_box": ljung_box,
        "whiteness": whiteness,
        "irf_periods": IRF_PERIODS,
        "irf_orthogonalization": {
            "method": "cholesky",
            "variable_order": list(variable_list),
        },
        "tables": {
            "irf": irf_rows,
            "irf_orthogonalized": irf_orth_rows,
        },
    }

    variables_meta: dict[str, Any] = {time: {"role": "time"}}
    for variable in variable_list:
        variables_meta[variable] = {"role": "endog"}

    generated_code = _generate_vecm_code(
        {
            "time": time,
            "variables": list(variable_list),
            "coint_rank": coint_rank_int,
            "k_ar_diff": k_ar_diff_int,
        }
    )

    return AnalysisResult(
        method=VECM_SPEC.method_id,
        dataset_id="",
        variables=variables_meta,
        sample_size=n_obs,
        preprocessing=list(validated.preprocessing),
        estimates=estimates,
        standard_errors=standard_errors,
        confidence_intervals=confidence_intervals,
        p_values=p_values,
        model_metrics=model_metrics,
        diagnostics=diagnostics,
        warnings=warnings_list,
        assumptions_checked=list(VECM_SPEC.assumptions),
        generated_code=generated_code,
        execution_log=execution_log,
        software_versions={
            "statsmodels": statsmodels.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    )


register_method(VAR_SPEC, run_var)
register_method(VECM_SPEC, run_vecm)
register_codegen(VAR_SPEC.method_id, _generate_var_code)
register_codegen(VECM_SPEC.method_id, _generate_vecm_code)
