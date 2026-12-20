"""Validation commune de la convention de données temporelles (Phase 22).

Une série temporelle est décrite par une colonne temporelle de type
``datetime`` et une colonne numérique de valeurs. La fréquence doit être
régulière et appartenir aux fréquences supportées par la spécification
(``D``, ``W``, ``M``, ``Q``, ``Y``). Une fréquence absente ou irrégulière
lève ``InvalidMethodInputError``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.errors import InvalidMethodInputError

SUPPORTED_FREQUENCIES = ("D", "W", "M", "Q", "Y")

_FREQUENCY_PATTERN = re.compile(r"^(\d*)([A-Z]+)(?:-[A-Z]+)?$")

_FREQUENCY_PREFIXES: dict[str, str] = {
    "D": "D",
    "W": "W",
    "M": "M",
    "ME": "M",
    "MS": "M",
    "Q": "Q",
    "QE": "Q",
    "QS": "Q",
    "Y": "Y",
    "YE": "Y",
    "YS": "Y",
    "A": "Y",
    "AE": "Y",
    "AS": "Y",
}


def normalize_frequency(raw_frequency: str) -> str:
    """Normalise une fréquence pandas vers ``D``, ``W``, ``M``, ``Q`` ou ``Y``.

    Args:
        raw_frequency: Fréquence retournée par pandas (ex. ``"ME"``,
            ``"QE-DEC"``, ``"W-SUN"``).

    Returns:
        La fréquence normalisée parmi ``D``, ``W``, ``M``, ``Q``, ``Y``.

    Raises:
        InvalidMethodInputError: Si la fréquence n'est pas supportée.
    """
    base = str(raw_frequency).upper()
    match = _FREQUENCY_PATTERN.match(base)
    if match is None:
        raise InvalidMethodInputError(
            f"Fréquence temporelle non supportée : {raw_frequency!r}. "
            f"Valeurs autorisées : {', '.join(SUPPORTED_FREQUENCIES)}."
        )
    code = match.group(2)
    canonical = _FREQUENCY_PREFIXES.get(code)
    if canonical is None:
        raise InvalidMethodInputError(
            f"Fréquence temporelle non supportée : {raw_frequency!r}. "
            f"Valeurs autorisées : {', '.join(SUPPORTED_FREQUENCIES)}."
        )
    return canonical


@dataclass
class ValidatedTimeSeries:
    """Série temporelle nettoyée et validée.

    Attributes:
        series: Série de valeurs indexée par les dates triées.
        frequency: Fréquence normalisée (``D``, ``W``, ``M``, ``Q`` ou ``Y``).
        raw_frequency: Fréquence brute détectée par pandas.
        n_obs_dropped: Nombre de lignes supprimées pour valeurs manquantes.
        preprocessing: Messages de prétraitement à reporter dans le résultat.
    """

    series: pd.Series
    frequency: str
    raw_frequency: str
    n_obs_dropped: int
    preprocessing: list[str]


def validate_timeseries_inputs(
    df: pd.DataFrame,
    time: str,
    value: str,
) -> ValidatedTimeSeries:
    """Valide et prépare une série temporelle selon la convention V2.

    Args:
        df: DataFrame contenant les données.
        time: Nom de la colonne temporelle (doit être de type datetime).
        value: Nom de la colonne numérique des valeurs.

    Returns:
        La série validée, triée et indexée par ses dates.

    Raises:
        InvalidMethodInputError: Si une colonne est absente, si la colonne
            temporelle n'est pas de type datetime, si la valeur n'est pas
            numérique, si les dates sont dupliquées ou si la fréquence est
            absente, irrégulière ou non supportée.
    """
    missing = [column for column in (time, value) if column not in df.columns]
    if missing:
        raise InvalidMethodInputError(f"Variables manquantes : {missing}")

    if not pd.api.types.is_datetime64_any_dtype(df[time]):
        raise InvalidMethodInputError(
            f"La colonne temporelle '{time}' doit être de type datetime."
        )

    if not pd.api.types.is_numeric_dtype(df[value]) or pd.api.types.is_bool_dtype(
        df[value]
    ):
        raise InvalidMethodInputError(f"La variable '{value}' doit être numérique.")

    if df[time].isna().any():
        raise InvalidMethodInputError(
            f"La colonne temporelle '{time}' contient des dates manquantes."
        )

    work = df[[time, value]].copy()
    if work.empty:
        raise InvalidMethodInputError(
            "Aucune observation valide après suppression des valeurs manquantes."
        )

    if work[time].duplicated().any():
        raise InvalidMethodInputError(
            f"La colonne temporelle '{time}' contient des dates en double."
        )

    preprocessing: list[str] = []
    if not work[time].is_monotonic_increasing:
        work = work.sort_values(time, kind="mergesort")
        preprocessing.append("Tri chronologique des observations.")

    # La fréquence est déterminée sur la grille temporelle complète, avant
    # toute suppression de valeur manquante. Cela permet de distinguer une
    # série simplement incomplète en valeurs d'une série à fréquence irrégulière.
    full_index = pd.DatetimeIndex(work[time])
    try:
        raw_frequency = pd.infer_freq(full_index)
    except ValueError as exc:
        raise InvalidMethodInputError(
            "Fréquence temporelle absente ou irrégulière : impossible de "
            "déterminer une fréquence régulière pour la série."
        ) from exc

    if raw_frequency is None:
        raise InvalidMethodInputError(
            "Fréquence temporelle absente ou irrégulière : la colonne "
            f"'{time}' doit être espacée régulièrement."
        )

    frequency = normalize_frequency(raw_frequency)

    n_before = len(work)
    work = work.dropna(subset=[value])
    n_dropped = n_before - len(work)
    if n_dropped:
        preprocessing.append(
            f"Suppression de {n_dropped} lignes avec valeurs manquantes."
        )

    if work.empty:
        raise InvalidMethodInputError(
            "Aucune observation valide après suppression des valeurs manquantes."
        )

    # Une valeur manquante interne crée un trou temporel : garder les lignes
    # restantes ferait croire à une série contiguë. On refuse explicitement
    # plutôt que de décaler silencieusement les observations. Les valeurs
    # manquantes en début ou fin de série restent autorisées (simple rognage).
    remaining_index = pd.DatetimeIndex(work[time])
    positions = full_index.get_indexer(remaining_index)
    contiguous = (
        len(positions) > 0
        and bool((positions >= 0).all())
        and np.array_equal(
            positions, np.arange(int(positions[0]), int(positions[-1]) + 1)
        )
    )
    if not contiguous:
        raise InvalidMethodInputError(
            "La série contient des valeurs manquantes internes : la fréquence "
            "régulière n'est pas préservée après suppression des valeurs "
            "manquantes. Fournissez une série complète ou traitez les valeurs "
            "manquantes en amont."
        )

    values_array = work[value].to_numpy(dtype=float)
    if not np.isfinite(values_array).all():
        raise InvalidMethodInputError(
            f"La variable '{value}' contient des valeurs non finies (inf ou NaN)."
        )

    datetimes = pd.DatetimeIndex(work[time], freq=raw_frequency)
    series = pd.Series(
        values_array,
        index=datetimes,
        name=value,
    )
    return ValidatedTimeSeries(
        series=series,
        frequency=frequency,
        raw_frequency=raw_frequency,
        n_obs_dropped=n_dropped,
        preprocessing=preprocessing,
    )


@dataclass
class ValidatedMultivariateTimeSeries:
    """Plusieurs séries temporelles alignées sur une même grille régulière.

    Attributes:
        frame: DataFrame indexé par les dates, colonnes dans l'ordre de
            ``variables``.
        frequency: Fréquence normalisée (``D``, ``W``, ``M``, ``Q`` ou ``Y``).
        raw_frequency: Fréquence brute détectée par pandas.
        n_obs_dropped: Nombre de lignes supprimées pour valeurs manquantes.
        preprocessing: Messages de prétraitement à reporter dans le résultat.
        time: Nom de la colonne temporelle d'origine.
        variables: Noms des colonnes numériques validées.
    """

    frame: pd.DataFrame
    frequency: str
    raw_frequency: str
    n_obs_dropped: int
    preprocessing: list[str]
    time: str
    variables: list[str]


def validate_multivariate_timeseries(
    df: pd.DataFrame,
    time: str,
    variables: Sequence[str],
) -> ValidatedMultivariateTimeSeries:
    """Valide plusieurs séries partageant une colonne temporelle unique.

    Applique la même convention que :func:`validate_timeseries_inputs` :
    colonne ``datetime`` régulière (``D``, ``W``, ``M``, ``Q``, ``Y``), valeurs
    numériques finies, suppression des seules valeurs manquantes en début ou
    fin de série et rejet explicite des valeurs manquantes internes (trou
    temporel).

    Args:
        df: DataFrame contenant les données.
        time: Nom de la colonne temporelle.
        variables: Noms des colonnes numériques à aligner.

    Returns:
        ``ValidatedMultivariateTimeSeries`` contenant les séries alignées.

    Raises:
        InvalidMethodInputError: Si les colonnes sont absentes, dupliquées,
            de mauvais type, si la fréquence est absente/irrégulière ou si des
            valeurs manquantes internes créent un trou temporel.
    """
    if not variables:
        raise InvalidMethodInputError(
            "Au moins une variable numérique est requise pour l'analyse."
        )
    variable_list = list(variables)
    if len(set(variable_list)) != len(variable_list):
        raise InvalidMethodInputError(
            "Les noms de variables doivent être distincts."
        )

    missing = [
        column
        for column in [time, *variable_list]
        if column not in df.columns
    ]
    if missing:
        raise InvalidMethodInputError(f"Variables manquantes : {missing}")

    if not pd.api.types.is_datetime64_any_dtype(df[time]):
        raise InvalidMethodInputError(
            f"La colonne temporelle '{time}' doit être de type datetime."
        )
    if df[time].isna().any():
        raise InvalidMethodInputError(
            f"La colonne temporelle '{time}' contient des dates manquantes."
        )
    for variable in variable_list:
        if not pd.api.types.is_numeric_dtype(
            df[variable]
        ) or pd.api.types.is_bool_dtype(df[variable]):
            raise InvalidMethodInputError(
                f"La variable '{variable}' doit être numérique."
            )

    work = df[[time, *variable_list]].copy()
    if work.empty:
        raise InvalidMethodInputError(
            "Aucune observation valide après suppression des valeurs manquantes."
        )
    if work[time].duplicated().any():
        raise InvalidMethodInputError(
            f"La colonne temporelle '{time}' contient des dates en double."
        )

    preprocessing: list[str] = []
    if not work[time].is_monotonic_increasing:
        work = work.sort_values(time, kind="mergesort")
        preprocessing.append("Tri chronologique des observations.")

    full_index = pd.DatetimeIndex(work[time])
    try:
        raw_frequency = pd.infer_freq(full_index)
    except ValueError as exc:
        raise InvalidMethodInputError(
            "Fréquence temporelle absente ou irrégulière : impossible de "
            "déterminer une fréquence régulière pour la série."
        ) from exc
    if raw_frequency is None:
        raise InvalidMethodInputError(
            "Fréquence temporelle absente ou irrégulière : la colonne "
            f"'{time}' doit être espacée régulièrement."
        )
    frequency = normalize_frequency(raw_frequency)

    n_before = len(work)
    work = work.dropna(subset=variable_list)
    n_dropped = n_before - len(work)
    if n_dropped:
        preprocessing.append(
            f"Suppression de {n_dropped} lignes avec valeurs manquantes."
        )
    if work.empty:
        raise InvalidMethodInputError(
            "Aucune observation valide après suppression des valeurs manquantes."
        )

    remaining_index = pd.DatetimeIndex(work[time])
    positions = full_index.get_indexer(remaining_index)
    contiguous = (
        len(positions) > 0
        and bool((positions >= 0).all())
        and np.array_equal(
            positions, np.arange(int(positions[0]), int(positions[-1]) + 1)
        )
    )
    if not contiguous:
        raise InvalidMethodInputError(
            "Les séries contiennent des valeurs manquantes internes : la "
            "fréquence régulière n'est pas préservée après suppression des "
            "valeurs manquantes. Fournissez des séries complètes ou traitez "
            "les valeurs manquantes en amont."
        )

    values_array = work[variable_list].to_numpy(dtype=float)
    if not np.isfinite(values_array).all():
        raise InvalidMethodInputError(
            "Les variables contiennent des valeurs non finies (inf ou NaN)."
        )

    frame = work.set_index(time)
    frame.index = pd.DatetimeIndex(frame.index, freq=raw_frequency)
    frame.index.name = time
    return ValidatedMultivariateTimeSeries(
        frame=frame,
        frequency=frequency,
        raw_frequency=raw_frequency,
        n_obs_dropped=n_dropped,
        preprocessing=preprocessing,
        time=time,
        variables=variable_list,
    )
