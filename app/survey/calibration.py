"""Calibration des poids pour enquêtes (Phase 23 T23.4).

Implémente trois procédures de calibration déléguées à R (package ``survey``) :

- ``run_poststratification`` : post-stratification sur une ou plusieurs
  variables catégorielles (``survey::postStratify``) ;
- ``run_raking`` : ajustement itératif sur marges connues
  (``survey::rake``) ;
- ``run_calibration`` : calibration générale linéaire, raking ou logit sur
  variables auxiliaires numériques (``survey::calibrate``).

Les poids ajustés ne sont pas stockés ligne à ligne dans ``AnalysisResult`` :
seul un résumé (avant / après / changement) est retourné dans
``model_metrics["tables"]["weights_summary"]``. Pour obtenir un DataFrame
contenant les poids calibrés ligne à ligne, utiliser
``apply_calibrated_weights``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from app.diagnostics.models import DiagnosticFinding, Severity
from app.errors import InvalidMethodInputError, StatisticalIDEError
from app.r_bridge.bridge import call_r_script_with_data
from app.results.codegen import register_codegen
from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, register_method
from app.survey.design import (
    NONPOSITIVE_WEIGHTS,
    SurveyDesign,
    validate_survey_design,
)
from app.survey.estimates import (
    _design_to_dict,
    _design_variables,
    _ensure_non_empty_name,
    _unique_column,
)

_CALIBRATION_ASSUMPTIONS = [
    "Plan de sondage correctement déclaré (poids, strates, grappes)",
    "Totaux ou marges de population connus et exacts",
    "Variables auxiliaires observées sans erreur de mesure systématique",
    "Échantillonnage probabiliste",
]

_DEFAULT_LOGIT_BOUNDS = (0.5, 2.0)

POSTSTRATIFICATION_SPEC = MethodSpec(
    method_id="survey_poststratification",
    label_fr="Post-stratification (enquête)",
    family="survey",
    engine="r",
    outcome_types=["categorical"],
    predictor_types=[],
    min_sample_size=2,
    assumptions=_CALIBRATION_ASSUMPTIONS,
    reference_impl="survey::postStratify",
    r_reference="survey::postStratify",
    phase=23,
    extra=None,
    default_params={"partial": False},
)

RAKING_SPEC = MethodSpec(
    method_id="survey_raking",
    label_fr="Calibration par raking (enquête)",
    family="survey",
    engine="r",
    outcome_types=["categorical"],
    predictor_types=[],
    min_sample_size=2,
    assumptions=_CALIBRATION_ASSUMPTIONS,
    reference_impl="survey::rake",
    r_reference="survey::rake",
    phase=23,
    extra=None,
    default_params={"max_iterations": 10, "epsilon": 1.0},
)

CALIBRATION_SPEC = MethodSpec(
    method_id="survey_calibration",
    label_fr="Calibration des poids (enquête)",
    family="survey",
    engine="r",
    outcome_types=["continuous"],
    predictor_types=["continuous"],
    min_sample_size=2,
    assumptions=_CALIBRATION_ASSUMPTIONS,
    reference_impl="survey::calibrate",
    r_reference="survey::calibrate",
    phase=23,
    extra=None,
    default_params={
        "calibration_method": "linear",
        "max_iterations": 50,
        "epsilon": 1e-7,
    },
)


@dataclass
class _PreparedCalibration:
    clean: pd.DataFrame
    positions: np.ndarray
    initial_weights: np.ndarray
    findings: list[DiagnosticFinding]
    preprocessing: list[str]
    execution_log: list[str]
    r_params: dict[str, Any]
    spec_params: dict[str, Any]
    variables: dict[str, dict[str, str]]


def _canonical_label(value: Any) -> str:
    """Convertit une modalité en chaîne canonique stable entre Python et R."""
    if value is None:
        raise InvalidMethodInputError(
            "Les modalités de calibration ne peuvent pas être manquantes."
        )
    if isinstance(value, (bool, np.bool_)):
        return "True" if bool(value) else "False"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            raise InvalidMethodInputError(
                "Les modalités de calibration doivent être des valeurs finies."
            )
        if number.is_integer():
            return str(int(number))
        return format(number, ".15g")
    try:
        if bool(pd.isna(value)):
            raise InvalidMethodInputError(
                "Les modalités de calibration ne peuvent pas être manquantes."
            )
    except (TypeError, ValueError):
        pass
    return str(value)


def _as_float(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise InvalidMethodInputError(
            f"Le paramètre '{name}' doit être numérique."
        ) from exc
    if not math.isfinite(number):
        raise InvalidMethodInputError(
            f"Le paramètre '{name}' doit être une valeur finie."
        )
    return number


def _normalize_columns(value: Any, name: str) -> list[str]:
    if isinstance(value, str):
        columns = [value]
    elif isinstance(value, (list, tuple)):
        columns = list(value)
    else:
        raise InvalidMethodInputError(
            f"Le paramètre '{name}' doit être un nom de colonne ou une liste "
            "de noms de colonnes."
        )
    if not columns:
        raise InvalidMethodInputError(
            f"Le paramètre '{name}' doit contenir au moins une colonne."
        )
    normalized: list[str] = []
    for column in columns:
        normalized.append(_ensure_non_empty_name(column, name))
    if len(set(normalized)) != len(normalized):
        raise InvalidMethodInputError(
            f"Le paramètre '{name}' contient des colonnes en double."
        )
    return normalized


def _prepare_calibration_data(
    df: pd.DataFrame,
    design: SurveyDesign,
    required_columns: list[str],
) -> tuple[
    pd.DataFrame,
    np.ndarray,
    list[DiagnosticFinding],
    list[str],
    list[str],
    np.ndarray,
]:
    if not isinstance(df, pd.DataFrame):
        raise InvalidMethodInputError(
            "Le paramètre 'df' doit être un pandas DataFrame."
        )
    if not isinstance(design, SurveyDesign):
        raise InvalidMethodInputError(
            "Le paramètre 'design' doit être une instance de SurveyDesign."
        )
    for column in required_columns:
        if column not in df.columns:
            raise InvalidMethodInputError(
                f"Colonne de calibration '{column}' absente des données."
            )

    findings = validate_survey_design(df, design)
    for finding in findings:
        if finding.code == NONPOSITIVE_WEIGHTS:
            raise InvalidMethodInputError(finding.message)

    columns: list[str] = list(required_columns)
    for design_column in (
        design.weight,
        design.strata,
        design.cluster,
        design.fpc,
    ):
        if design_column is not None and design_column not in columns:
            columns.append(design_column)

    valid_mask = df[columns].notna().all(axis=1)
    clean = df.loc[valid_mask, columns].copy()
    positions = np.flatnonzero(valid_mask.to_numpy())
    if len(clean) < 2:
        raise InvalidMethodInputError(
            "Pas assez d'observations valides pour la calibration (minimum 2)."
        )

    preprocessing: list[str] = []
    execution_log: list[str] = []
    n_dropped = len(df) - len(clean)
    if n_dropped > 0:
        message = f"Suppression de {n_dropped} lignes avec valeurs manquantes."
        preprocessing.append(message)
        execution_log.append(message)

    if design.weight is None:
        initial_weights = np.ones(len(clean), dtype=float)
    else:
        initial_weights = clean[design.weight].to_numpy(dtype=float)
    if not np.all(np.isfinite(initial_weights)):
        raise InvalidMethodInputError(
            "La colonne de poids contient des valeurs non finies."
        )

    return (
        clean,
        initial_weights,
        findings,
        preprocessing,
        execution_log,
        positions,
    )


def _normalize_poststrat_population(
    population: Any,
    strata_columns: list[str],
) -> pd.DataFrame:
    if isinstance(population, pd.DataFrame):
        pop = population.copy()
    elif isinstance(population, Mapping):
        if len(strata_columns) != 1:
            raise InvalidMethodInputError(
                "Avec plusieurs variables de strates, 'population' doit être "
                "un DataFrame ou une liste d'enregistrements."
            )
        if not population:
            raise InvalidMethodInputError(
                "La population de post-stratification est vide."
            )
        pop = pd.DataFrame(
            {
                strata_columns[0]: list(population.keys()),
                "Freq": list(population.values()),
            }
        )
    elif isinstance(population, (list, tuple)):
        if not population:
            raise InvalidMethodInputError(
                "La population de post-stratification est vide."
            )
        try:
            pop = pd.DataFrame(list(population))
        except (TypeError, ValueError) as exc:
            raise InvalidMethodInputError(
                "'population' doit être convertible en DataFrame."
            ) from exc
    else:
        raise InvalidMethodInputError(
            "'population' doit être un DataFrame, un dictionnaire ou une "
            "liste d'enregistrements."
        )

    missing = [col for col in strata_columns if col not in pop.columns]
    if missing:
        raise InvalidMethodInputError(
            "Colonnes de strates absentes de 'population' : "
            + ", ".join(missing)
            + "."
        )
    if pop.isna().any().any():
        raise InvalidMethodInputError(
            "La population de post-stratification contient des valeurs manquantes."
        )

    if "Freq" in pop.columns:
        freq_column = "Freq"
    elif "total" in pop.columns:
        freq_column = "total"
    elif "count" in pop.columns:
        freq_column = "count"
    else:
        extra_columns = [c for c in pop.columns if c not in strata_columns]
        if len(extra_columns) != 1:
            raise InvalidMethodInputError(
                "La population doit contenir une unique colonne d'effectifs "
                "(nommée 'Freq', 'total', 'count' ou unique colonne "
                "supplémentaire)."
            )
        freq_column = extra_columns[0]

    result = pop[[*strata_columns, freq_column]].copy()
    for column in strata_columns:
        result[column] = result[column].map(_canonical_label)
    numeric_freq = pd.to_numeric(result[freq_column], errors="coerce")
    if numeric_freq.isna().any() or not np.all(
        np.isfinite(numeric_freq.to_numpy(dtype=float))
    ):
        raise InvalidMethodInputError(
            "Les effectifs de population doivent être numériques et finis."
        )
    if (numeric_freq <= 0).any():
        raise InvalidMethodInputError(
            "Les effectifs de population doivent être strictement positifs."
        )
    result[freq_column] = numeric_freq.astype(float)
    if result.duplicated(subset=strata_columns).any():
        raise InvalidMethodInputError(
            "La population contient des strates en double."
        )
    return result.rename(columns={freq_column: "Freq"})


def _prepare_poststratification_inputs(
    df: pd.DataFrame,
    design: SurveyDesign,
    strata: Any,
    population: Any,
    partial: Any = False,
) -> _PreparedCalibration:
    strata_columns = _normalize_columns(strata, "strata")
    if not isinstance(partial, (bool, np.bool_)):
        raise InvalidMethodInputError(
            "Le paramètre 'partial' doit être un booléen."
        )
    partial_flag = bool(partial)

    (
        clean,
        initial_weights,
        findings,
        preprocessing,
        execution_log,
        positions,
    ) = _prepare_calibration_data(df, design, strata_columns)
    clean = clean.copy()
    for column in strata_columns:
        clean[column] = clean[column].map(_canonical_label)

    pop = _normalize_poststrat_population(population, strata_columns)

    pop_records: list[dict[str, Any]] = []
    for _, row in pop.iterrows():
        record: dict[str, Any] = {
            column: str(row[column]) for column in strata_columns
        }
        record["Freq"] = float(row["Freq"])
        pop_records.append(record)

    pop_keys = {
        tuple(record[column] for column in strata_columns)
        for record in pop_records
    }
    sample_keys = {
        tuple(key)
        for key in clean[strata_columns]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    }
    missing_in_population = sorted(sample_keys - pop_keys)
    if missing_in_population:
        raise InvalidMethodInputError(
            "Strates présentes dans l'échantillon mais absentes de la "
            f"population : {missing_in_population}."
        )
    absent_from_sample = sorted(pop_keys - sample_keys)
    if absent_from_sample and not partial_flag:
        raise InvalidMethodInputError(
            "Strates présentes dans la population mais absentes de "
            f"l'échantillon : {absent_from_sample}. Utiliser partial=True "
            "pour les ignorer."
        )

    r_params: dict[str, Any] = {
        "method": "poststratification",
        "design": _design_to_dict(design),
        "categorical_vars": strata_columns,
        "numeric_vars": [],
        "strata": strata_columns,
        "population": pop_records,
        "partial": partial_flag,
    }
    spec_params: dict[str, Any] = {
        "strata": strata_columns,
        "population": pop_records,
        "partial": partial_flag,
    }
    variables = _design_variables(design, None)
    for column in strata_columns:
        variables[column] = {"role": "calibration_strata"}

    return _PreparedCalibration(
        clean=clean,
        positions=positions,
        initial_weights=initial_weights,
        findings=findings,
        preprocessing=preprocessing,
        execution_log=execution_log,
        r_params=r_params,
        spec_params=spec_params,
        variables=variables,
    )


def _prepare_raking_inputs(
    df: pd.DataFrame,
    design: SurveyDesign,
    margins: Any,
    max_iterations: Any = 10,
    epsilon: Any = 1.0,
) -> _PreparedCalibration:
    if not isinstance(margins, Mapping) or not margins:
        raise InvalidMethodInputError(
            "Le paramètre 'margins' doit être un dictionnaire non vide "
            "{variable: {modalité: total}}."
        )
    if (
        isinstance(max_iterations, bool)
        or not isinstance(max_iterations, int)
        or max_iterations < 1
    ):
        raise InvalidMethodInputError(
            "Le paramètre 'max_iterations' doit être un entier >= 1."
        )
    epsilon_value = _as_float(epsilon, "epsilon")
    if epsilon_value <= 0:
        raise InvalidMethodInputError(
            "Le paramètre 'epsilon' doit être strictement positif."
        )

    margin_variables: list[str] = []
    for variable in margins:
        margin_variables.append(_ensure_non_empty_name(variable, "margins"))
    if len(set(margin_variables)) != len(margin_variables):
        raise InvalidMethodInputError(
            "Les variables de marges contiennent des doublons."
        )

    (
        clean,
        initial_weights,
        findings,
        preprocessing,
        execution_log,
        positions,
    ) = _prepare_calibration_data(df, design, margin_variables)
    clean = clean.copy()
    for variable in margin_variables:
        clean[variable] = clean[variable].map(_canonical_label)

    margin_specs: list[dict[str, Any]] = []
    spec_margins: dict[str, dict[str, float]] = {}
    for variable in margin_variables:
        mapping = margins[variable]
        if not isinstance(mapping, Mapping) or not mapping:
            raise InvalidMethodInputError(
                f"La marge de '{variable}' doit être un dictionnaire non vide."
            )
        totals: dict[str, float] = {}
        for level, total in mapping.items():
            label = _canonical_label(level)
            if label in totals:
                raise InvalidMethodInputError(
                    f"Modalités en double dans la marge de '{variable}'."
                )
            total_value = _as_float(total, f"margins[{variable}][{label}]")
            if total_value <= 0:
                raise InvalidMethodInputError(
                    f"Les totaux de la marge de '{variable}' doivent être "
                    "strictement positifs."
                )
            totals[label] = total_value

        sample_levels = set(clean[variable].unique())
        population_levels = set(totals)
        missing_in_population = sorted(sample_levels - population_levels)
        if missing_in_population:
            raise InvalidMethodInputError(
                f"Modalités de '{variable}' présentes dans l'échantillon mais "
                f"absentes des marges : {missing_in_population}."
            )
        absent_from_sample = sorted(population_levels - sample_levels)
        if absent_from_sample:
            raise InvalidMethodInputError(
                f"Modalités de '{variable}' présentes dans les marges mais "
                f"absentes de l'échantillon : {absent_from_sample}."
            )

        ordered = sorted(totals.items(), key=lambda item: item[0])
        levels = [label for label, _ in ordered]
        values = [value for _, value in ordered]
        margin_specs.append(
            {"variable": variable, "levels": levels, "totals": values}
        )
        spec_margins[variable] = dict(ordered)

    margin_sums = [sum(m["totals"]) for m in margin_specs]
    if len(margin_sums) > 1:
        max_sum = max(margin_sums)
        if max(abs(s - max_sum) for s in margin_sums) > 1e-6 * max(1.0, max_sum):
            raise InvalidMethodInputError(
                "Les totaux des différentes marges doivent être égaux "
                f"(obtenu : {margin_sums})."
            )

    r_params: dict[str, Any] = {
        "method": "raking",
        "design": _design_to_dict(design),
        "categorical_vars": margin_variables,
        "numeric_vars": [],
        "margins": spec_margins,
        "max_iterations": int(max_iterations),
        "epsilon": float(epsilon_value),
    }
    spec_params: dict[str, Any] = {
        "margins": spec_margins,
        "max_iterations": int(max_iterations),
        "epsilon": float(epsilon_value),
    }
    variables = _design_variables(design, None)
    for variable in margin_variables:
        variables[variable] = {"role": "calibration_margin"}

    return _PreparedCalibration(
        clean=clean,
        positions=positions,
        initial_weights=initial_weights,
        findings=findings,
        preprocessing=preprocessing,
        execution_log=execution_log,
        r_params=r_params,
        spec_params=spec_params,
        variables=variables,
    )


def _normalize_calibration_method(method: Any) -> str:
    if not isinstance(method, str) or not method.strip():
        raise InvalidMethodInputError(
            "Le paramètre 'method' doit être une chaîne non vide."
        )
    normalized = method.strip().lower()
    if normalized not in {"linear", "raking", "logit"}:
        raise InvalidMethodInputError(
            f"Méthode de calibration non supportée : '{method}'. Choisir : "
            "linear, raking ou logit."
        )
    return normalized


def _normalize_bounds(
    bounds: Any, method: str
) -> tuple[float, float] | None:
    if bounds is None:
        return _DEFAULT_LOGIT_BOUNDS if method == "logit" else None
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
        raise InvalidMethodInputError(
            "Le paramètre 'bounds' doit être un couple (borne_inférieure, "
            "borne_supérieure)."
        )
    lower = _as_float(bounds[0], "bounds")
    upper = _as_float(bounds[1], "bounds")
    if lower <= 0 or upper <= lower:
        raise InvalidMethodInputError(
            "Les bornes doivent vérifier 0 < borne_inférieure < borne_supérieure."
        )
    return lower, upper


def _prepare_calibration_inputs(
    df: pd.DataFrame,
    design: SurveyDesign,
    variables: Any,
    population_totals: Any,
    method: Any = "linear",
    population_size: Any = None,
    bounds: Any = None,
    max_iterations: Any = 50,
    epsilon: Any = 1e-7,
) -> _PreparedCalibration:
    calibration_variables = _normalize_columns(variables, "variables")
    calibration_method = _normalize_calibration_method(method)
    if not isinstance(population_totals, Mapping):
        raise InvalidMethodInputError(
            "Le paramètre 'population_totals' doit être un dictionnaire "
            "{variable: total}."
        )
    missing_totals = [
        v for v in calibration_variables if v not in population_totals
    ]
    extra_totals = [
        str(key)
        for key in population_totals
        if key not in set(calibration_variables)
    ]
    if missing_totals or extra_totals:
        raise InvalidMethodInputError(
            "Les clés de 'population_totals' doivent correspondre exactement "
            f"aux variables. Manquantes : {missing_totals} ; "
            f"inattendues : {extra_totals}."
        )
    totals = {
        variable: _as_float(
            population_totals[variable],
            f"population_totals[{variable}]",
        )
        for variable in calibration_variables
    }
    if (
        isinstance(max_iterations, bool)
        or not isinstance(max_iterations, int)
        or max_iterations < 1
    ):
        raise InvalidMethodInputError(
            "Le paramètre 'max_iterations' doit être un entier >= 1."
        )
    epsilon_value = _as_float(epsilon, "epsilon")
    if epsilon_value <= 0:
        raise InvalidMethodInputError(
            "Le paramètre 'epsilon' doit être strictement positif."
        )
    normalized_bounds = _normalize_bounds(bounds, calibration_method)

    (
        clean,
        initial_weights,
        findings,
        preprocessing,
        execution_log,
        positions,
    ) = _prepare_calibration_data(df, design, calibration_variables)
    clean = clean.copy()
    for variable in calibration_variables:
        if pd.api.types.is_bool_dtype(clean[variable]):
            clean[variable] = clean[variable].astype(float)
        elif not pd.api.types.is_numeric_dtype(clean[variable]):
            raise InvalidMethodInputError(
                f"La variable auxiliaire '{variable}' doit être numérique "
                "pour la calibration."
            )
        values = clean[variable].to_numpy(dtype=float)
        if not np.all(np.isfinite(values)):
            raise InvalidMethodInputError(
                f"La variable auxiliaire '{variable}' contient des valeurs "
                "non finies."
            )

    if population_size is None:
        population_size_value = float(initial_weights.sum())
    else:
        population_size_value = _as_float(population_size, "population_size")
    if population_size_value <= 0:
        raise InvalidMethodInputError(
            "Le paramètre 'population_size' doit être strictement positif."
        )

    population_vector = [population_size_value] + [
        totals[variable] for variable in calibration_variables
    ]
    r_params: dict[str, Any] = {
        "method": "calibration",
        "design": _design_to_dict(design),
        "categorical_vars": [],
        "numeric_vars": calibration_variables,
        "variables": calibration_variables,
        "population": population_vector,
        "calibration_method": calibration_method,
        "bounds": list(normalized_bounds) if normalized_bounds is not None else None,
        "max_iterations": int(max_iterations),
        "epsilon": float(epsilon_value),
    }
    spec_params: dict[str, Any] = {
        "variables": calibration_variables,
        "population_totals": totals,
        "calibration_method": calibration_method,
        "population_size": population_size_value,
        "bounds": list(normalized_bounds) if normalized_bounds is not None else None,
        "max_iterations": int(max_iterations),
        "epsilon": float(epsilon_value),
    }
    result_variables = _design_variables(design, None)
    for variable in calibration_variables:
        result_variables[variable] = {"role": "calibration_variable"}

    return _PreparedCalibration(
        clean=clean,
        positions=positions,
        initial_weights=initial_weights,
        findings=findings,
        preprocessing=preprocessing,
        execution_log=execution_log,
        r_params=r_params,
        spec_params=spec_params,
        variables=result_variables,
    )


def _execute_calibration(
    clean: pd.DataFrame, r_params: dict[str, Any]
) -> tuple[dict[str, Any], np.ndarray]:
    raw = call_r_script_with_data("survey_calibration.R", clean, r_params)
    if not isinstance(raw, dict):
        raise StatisticalIDEError(
            "Le script R de calibration n'a pas retourné un objet JSON valide."
        )
    if raw.get("error"):
        raise StatisticalIDEError(
            f"Erreur R (survey_calibration) : {raw['error']}"
        )
    raw_weights = raw.get("weights")
    if isinstance(raw_weights, (int, float)) and not isinstance(raw_weights, bool):
        weights = np.array([float(raw_weights)], dtype=float)
    elif isinstance(raw_weights, list):
        try:
            weights = np.asarray(raw_weights, dtype=float)
        except (TypeError, ValueError) as exc:
            raise StatisticalIDEError(
                "Les poids calibrés retournés par R sont invalides."
            ) from exc
    else:
        raise StatisticalIDEError(
            "Le script R de calibration n'a pas retourné de poids."
        )
    if weights.ndim != 1 or len(weights) != len(clean):
        raise StatisticalIDEError(
            "Le nombre de poids calibrés retournés par R ne correspond pas "
            "au nombre d'observations."
        )
    if not np.all(np.isfinite(weights)):
        raise StatisticalIDEError(
            "Les poids calibrés retournés par R contiennent des valeurs non finies."
        )
    return raw, weights


def _describe_weights(stage: str, weights: np.ndarray) -> dict[str, Any]:
    values = np.asarray(weights, dtype=float)
    mean = float(values.mean())
    std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    return {
        "stage": stage,
        "n": int(values.size),
        "sum": float(values.sum()),
        "mean": mean,
        "std": std,
        "cv": float(std / mean) if mean != 0 else None,
        "min": float(values.min()),
        "max": float(values.max()),
        "q25": float(np.quantile(values, 0.25)),
        "median": float(np.median(values)),
        "q75": float(np.quantile(values, 0.75)),
    }


def _weights_summary(
    initial_weights: np.ndarray, calibrated_weights: np.ndarray
) -> list[dict[str, Any]]:
    initial = np.asarray(initial_weights, dtype=float)
    calibrated = np.asarray(calibrated_weights, dtype=float)
    ratio = calibrated / initial
    difference = calibrated - initial
    rows = [
        _describe_weights("initial", initial),
        _describe_weights("calibrated", calibrated),
    ]
    rows.append(
        {
            "stage": "change",
            "n_changed": int(np.sum(np.abs(difference) > 1e-12)),
            "sum_ratio": float(calibrated.sum() / initial.sum()),
            "min_ratio": float(ratio.min()),
            "max_ratio": float(ratio.max()),
            "mean_ratio": float(ratio.mean()),
            "max_abs_relative_change": float(np.max(np.abs(ratio - 1.0))),
        }
    )
    return rows


def _finalize_calibration_result(
    *,
    spec: MethodSpec,
    method_name: str,
    design: SurveyDesign,
    prepared: _PreparedCalibration,
    raw: dict[str, Any],
    calibrated_weights: np.ndarray,
    generated_code: str,
) -> AnalysisResult:
    raw_warnings = raw.get("warnings")
    if isinstance(raw_warnings, str):
        warnings = [raw_warnings]
    elif isinstance(raw_warnings, (list, tuple)):
        warnings = [str(w) for w in raw_warnings]
    elif raw_warnings is None:
        warnings = []
    else:
        warnings = [str(raw_warnings)]
    converged = bool(raw.get("converged", True))

    diagnostics: list[DiagnosticFinding] = list(prepared.findings)
    if not converged:
        diagnostics.append(
            DiagnosticFinding(
                code="NONCONVERGENCE",
                severity=Severity.CERTAIN_ISSUE,
                message=(
                    "L'algorithme de calibration n'a pas convergé. Les poids "
                    "ajustés ne satisfont pas exactement les marges cibles ; "
                    "augmenter max_iterations ou vérifier la cohérence des marges."
                ),
                details={"converged": False, "warnings": warnings},
            )
        )
    nonpositive_mask = calibrated_weights <= 0
    n_nonpositive = int(nonpositive_mask.sum())
    if n_nonpositive > 0:
        diagnostics.append(
            DiagnosticFinding(
                code=NONPOSITIVE_WEIGHTS,
                severity=Severity.CERTAIN_ISSUE,
                message=(
                    f"La calibration produit {n_nonpositive} poids nul(s) ou "
                    "négatif(s). Ces poids ne sont pas valides pour une "
                    "estimation d'enquête ; envisager une autre méthode de "
                    "calibration ou des bornes."
                ),
                details={
                    "stage": "calibrated",
                    "n_nonpositive": n_nonpositive,
                    "min_value": float(calibrated_weights.min()),
                },
            )
        )

    n_obs = int(raw.get("n_obs", len(prepared.clean)))
    summary = _weights_summary(
        prepared.initial_weights, calibrated_weights
    )
    calibration_spec = {
        "method": method_name,
        "design": _design_to_dict(design),
        "params": prepared.spec_params,
    }
    prepared.execution_log.append(
        f"Calibration '{method_name}' appliquée sur {n_obs} observations "
        "(R, package survey)."
    )
    return AnalysisResult(
        method=spec.method_id,
        dataset_id="",
        variables=prepared.variables,
        sample_size=n_obs,
        preprocessing=prepared.preprocessing,
        estimates={},
        standard_errors={},
        confidence_intervals={},
        p_values={},
        model_metrics={
            "method_family": spec.family,
            "calibration_method": method_name,
            "n_obs_used": n_obs,
            "design": _design_to_dict(design),
            "converged": converged,
            "tables": {"weights_summary": summary},
            "calibration_spec": calibration_spec,
        },
        diagnostics=diagnostics,
        warnings=warnings,
        assumptions_checked=list(spec.assumptions),
        generated_code=generated_code,
        execution_log=prepared.execution_log,
        software_versions={
            "r": raw.get("r_version"),
            "survey": raw.get("survey_version"),
            "pandas": pd.__version__,
        },
    )


def _generate_calibration_code(params: dict[str, Any]) -> str:
    method_name = params.get("method", "calibration")
    design_data = params.get("design", {})
    spec_params = params.get("params", {})
    design_expr = (
        "SurveyDesign("
        f"weight={design_data.get('weight')!r}, "
        f"strata={design_data.get('strata')!r}, "
        f"cluster={design_data.get('cluster')!r}, "
        f"fpc={design_data.get('fpc')!r}, "
        f"nest={bool(design_data.get('nest', False))!r}, "
        f"domain={params.get('design_domain')!r})"
    )
    if method_name == "poststratification":
        function_name = "run_poststratification"
        call = (
            f"{function_name}(df, design, strata={spec_params['strata']!r}, "
            f"population={spec_params['population']!r}, "
            f"partial={spec_params['partial']!r})"
        )
    elif method_name == "raking":
        function_name = "run_raking"
        call = (
            f"{function_name}(df, design, margins={spec_params['margins']!r}, "
            f"max_iterations={spec_params['max_iterations']!r}, "
            f"epsilon={spec_params['epsilon']!r})"
        )
    else:
        function_name = "run_calibration"
        call = (
            f"{function_name}(df, design, variables={spec_params['variables']!r}, "
            f"population_totals={spec_params['population_totals']!r}, "
            f"method={spec_params['calibration_method']!r}, "
            f"population_size={spec_params['population_size']!r}, "
            f"bounds={spec_params['bounds']!r}, "
            f"max_iterations={spec_params['max_iterations']!r}, "
            f"epsilon={spec_params['epsilon']!r})"
        )
    return f'''# Calibration des poids pour enquête (R : package survey)
import pandas as pd
from app.survey.design import SurveyDesign
from app.survey.calibration import apply_calibrated_weights, {function_name}

df = pd.read_csv("donnees.csv")
design = {design_expr}
result = {call}
df_cal = apply_calibrated_weights(df, result)
print(result.model_metrics["tables"]["weights_summary"])
'''


def run_poststratification(
    df: pd.DataFrame,
    design: SurveyDesign,
    strata: str | list[str],
    population: pd.DataFrame | Mapping[Any, float] | list[dict[str, Any]],
    partial: bool = False,
) -> AnalysisResult:
    """Ajuste les poids par post-stratification (``survey::postStratify``).

    Args:
        df: Données de l'enquête.
        design: Plan de sondage déclaré.
        strata: Colonne ou liste de colonnes de stratification.
        population: Effectifs de population par strate. Peut être un
            DataFrame (colonnes de strates + colonne d'effectifs ``Freq``),
            un dictionnaire ``{modalité: effectif}`` pour une seule variable
            de strates, ou une liste d'enregistrements.
        partial: Si ``True``, ignore les strates présentes dans la population
            mais absentes de l'échantillon.

    Returns:
        ``AnalysisResult`` avec le résumé des poids avant/après calibration
        dans ``model_metrics["tables"]["weights_summary"]``.
    """
    prepared = _prepare_poststratification_inputs(
        df, design, strata, population, partial
    )
    raw, calibrated_weights = _execute_calibration(
        prepared.clean, prepared.r_params
    )
    return _finalize_calibration_result(
        spec=POSTSTRATIFICATION_SPEC,
        method_name="poststratification",
        design=design,
        prepared=prepared,
        raw=raw,
        calibrated_weights=calibrated_weights,
        generated_code=_generate_calibration_code(
            {
                "method": "poststratification",
                "design": _design_to_dict(design),
                "design_domain": design.domain,
                "params": prepared.spec_params,
            }
        ),
    )


def run_raking(
    df: pd.DataFrame,
    design: SurveyDesign,
    margins: Mapping[str, Mapping[Any, float]],
    max_iterations: int = 10,
    epsilon: float = 1.0,
) -> AnalysisResult:
    """Ajuste les poids par raking sur plusieurs marges (``survey::rake``).

    Args:
        df: Données de l'enquête.
        design: Plan de sondage déclaré.
        margins: Dictionnaire ``{variable: {modalité: total_population}}``.
            Les totaux des différentes marges doivent être égaux.
        max_iterations: Nombre maximal d'itérations.
        epsilon: Tolérance de convergence (si < 1, proportion du total des
            poids ; sinon écart absolu sur les totaux).

    Returns:
        ``AnalysisResult`` avec le résumé des poids avant/après calibration
        dans ``model_metrics["tables"]["weights_summary"]``. Un diagnostic
        ``NONCONVERGENCE`` est ajouté si le raking n'a pas convergé.
    """
    prepared = _prepare_raking_inputs(
        df, design, margins, max_iterations, epsilon
    )
    raw, calibrated_weights = _execute_calibration(
        prepared.clean, prepared.r_params
    )
    return _finalize_calibration_result(
        spec=RAKING_SPEC,
        method_name="raking",
        design=design,
        prepared=prepared,
        raw=raw,
        calibrated_weights=calibrated_weights,
        generated_code=_generate_calibration_code(
            {
                "method": "raking",
                "design": _design_to_dict(design),
                "design_domain": design.domain,
                "params": prepared.spec_params,
            }
        ),
    )


def run_calibration(
    df: pd.DataFrame,
    design: SurveyDesign,
    variables: str | list[str],
    population_totals: Mapping[str, float],
    method: str = "linear",
    population_size: float | None = None,
    bounds: tuple[float, float] | None = None,
    max_iterations: int = 50,
    epsilon: float = 1e-7,
) -> AnalysisResult:
    """Ajuste les poids par calibration sur variables auxiliaires.

    Délègue le calcul à ``survey::calibrate`` (méthodes ``linear``,
    ``raking`` ou ``logit``).

    Args:
        df: Données de l'enquête.
        design: Plan de sondage déclaré.
        variables: Variable ou liste de variables auxiliaires numériques.
        population_totals: Totaux de population connus pour chaque variable
            auxiliaire, ``{variable: total}``.
        method: Méthode de calibration : ``linear``, ``raking`` ou ``logit``.
        population_size: Taille de la population (total de poids cible). Par
            défaut, la somme des poids initiaux est conservée.
        bounds: Bornes multiplicatives ``(inf, sup)`` pour la méthode
            ``logit`` (défaut ``(0.5, 2.0)``).
        max_iterations: Nombre maximal d'itérations.
        epsilon: Tolérance de convergence.

    Returns:
        ``AnalysisResult`` avec le résumé des poids avant/après calibration
        dans ``model_metrics["tables"]["weights_summary"]``.
    """
    prepared = _prepare_calibration_inputs(
        df,
        design,
        variables,
        population_totals,
        method,
        population_size,
        bounds,
        max_iterations,
        epsilon,
    )
    raw, calibrated_weights = _execute_calibration(
        prepared.clean, prepared.r_params
    )
    return _finalize_calibration_result(
        spec=CALIBRATION_SPEC,
        method_name="calibration",
        design=design,
        prepared=prepared,
        raw=raw,
        calibrated_weights=calibrated_weights,
        generated_code=_generate_calibration_code(
            {
                "method": "calibration",
                "design": _design_to_dict(design),
                "design_domain": design.domain,
                "params": prepared.spec_params,
            }
        ),
    )


def apply_calibrated_weights(
    df: pd.DataFrame,
    design: SurveyDesign | AnalysisResult,
    *,
    method: str | None = None,
    weight_column: str | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Retourne une copie de ``df`` avec les poids calibrés ligne à ligne.

    Deux modes d'appel sont supportés :

    - ``apply_calibrated_weights(df, design, method="poststratification", ...)``
      avec les mêmes paramètres que la fonction ``run_*`` correspondante ;
    - ``apply_calibrated_weights(df, result)`` où ``result`` est
      l'``AnalysisResult`` retourné par une fonction de calibration : la
      spécification de calibration est relue depuis
      ``result.model_metrics["calibration_spec"]`` et les poids sont recalculés
      de façon déterministe.

    Args:
        df: Données de l'enquête (mêmes lignes que celles utilisées pour la
            calibration ; les lignes incomplètes reçoivent ``NaN``).
        design: Plan de sondage ou ``AnalysisResult`` de calibration.
        method: Méthode de calibration lorsque ``design`` est un
            ``SurveyDesign`` : ``poststratification``, ``raking`` ou
            ``calibration``.
        weight_column: Nom de la colonne de poids calibrés à créer. Par défaut
            ``"<poids>_calibrated"`` ou ``"calibrated_weight"``.
        **kwargs: Paramètres spécifiques à la méthode de calibration.

    Returns:
        DataFrame copié avec une colonne supplémentaire contenant les poids
        calibrés (``NaN`` pour les lignes écartées pour valeurs manquantes).
    """
    if isinstance(design, AnalysisResult):
        if method is not None or kwargs:
            raise InvalidMethodInputError(
                "Lorsque 'design' est un AnalysisResult, les paramètres de "
                "calibration sont lus depuis le résultat."
            )
        calibration_spec = design.model_metrics.get("calibration_spec")
        if not isinstance(calibration_spec, dict):
            raise InvalidMethodInputError(
                "L'AnalysisResult ne contient pas de spécification de "
                "calibration."
            )
        design_obj = SurveyDesign(**calibration_spec.get("design", {}))
        method = calibration_spec.get("method")
        params = calibration_spec.get("params")
        if not isinstance(params, dict):
            raise InvalidMethodInputError(
                "La spécification de calibration du résultat est incomplète."
            )
        kwargs = dict(params)
    else:
        design_obj = design
        if method is None:
            raise InvalidMethodInputError(
                "Le paramètre 'method' est requis lorsque 'design' est un "
                "SurveyDesign."
            )

    if not isinstance(method, str) or not method:
        raise InvalidMethodInputError(
            "Le paramètre 'method' doit être une chaîne non vide."
        )
    method_normalized = method.strip().lower()
    aliases = {
        "poststratification": "poststratification",
        "post-stratification": "poststratification",
        "post_stratification": "poststratification",
        "raking": "raking",
        "calibration": "calibration",
        "calibrate": "calibration",
    }
    canonical_method = aliases.get(method_normalized)
    if canonical_method is None:
        raise InvalidMethodInputError(
            f"Méthode de calibration inconnue : '{method}'. Choisir : "
            "poststratification, raking ou calibration."
        )

    if canonical_method == "poststratification":
        prepared = _prepare_poststratification_inputs(
            df,
            design_obj,
            kwargs.get("strata"),
            kwargs.get("population"),
            kwargs.get("partial", False),
        )
    elif canonical_method == "raking":
        prepared = _prepare_raking_inputs(
            df,
            design_obj,
            kwargs.get("margins"),
            kwargs.get("max_iterations", 10),
            kwargs.get("epsilon", 1.0),
        )
    else:
        prepared = _prepare_calibration_inputs(
            df,
            design_obj,
            kwargs.get("variables"),
            kwargs.get("population_totals"),
            kwargs.get("calibration_method", "linear"),
            kwargs.get("population_size"),
            kwargs.get("bounds"),
            kwargs.get("max_iterations", 50),
            kwargs.get("epsilon", 1e-7),
        )

    _, calibrated_weights = _execute_calibration(
        prepared.clean, prepared.r_params
    )
    output = df.copy()
    if weight_column is None:
        base_name = (
            f"{design_obj.weight}_calibrated"
            if design_obj.weight is not None
            else "calibrated_weight"
        )
        if base_name in output.columns:
            column_name = _unique_column(output.columns, base_name)
        else:
            column_name = base_name
    else:
        column_name = _ensure_non_empty_name(weight_column, "weight_column")

    calibrated_column = np.full(len(output), np.nan, dtype=float)
    calibrated_column[prepared.positions] = calibrated_weights
    output[column_name] = calibrated_column
    return output


from dataclasses import replace as _dc_replace

register_method(POSTSTRATIFICATION_SPEC, run_poststratification)
register_method(RAKING_SPEC, run_raking)
register_method(CALIBRATION_SPEC, run_calibration)

# Alias IDs alignés sur les noms d'outils (dette registre T27.2)
for _spec, _fn, _alias in [
    (POSTSTRATIFICATION_SPEC, run_poststratification, "poststratification"),
    (RAKING_SPEC, run_raking, "raking"),
    (CALIBRATION_SPEC, run_calibration, "calibration"),
]:
    try:
        register_method(_dc_replace(_spec, method_id=_alias), _fn)
    except Exception:  # noqa: BLE001, S110
        pass
register_codegen(
    POSTSTRATIFICATION_SPEC.method_id, _generate_calibration_code
)
register_codegen(RAKING_SPEC.method_id, _generate_calibration_code)
register_codegen(CALIBRATION_SPEC.method_id, _generate_calibration_code)
