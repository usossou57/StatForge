"""Validation commune des conventions de données de survie (Phase 21).

La spécification V2 impose que les variables de temps et d'événement portent
respectivement les rôles ``"duration"`` et ``"event"`` dans le dictionnaire de
données. Ces fonctions centralisent également les vérifications de base sur le
DataFrame (colonnes présentes, durée numérique, indicatrice binaire).
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from app.errors import InvalidMethodInputError


def validate_survival_roles(
    data_dictionary: Any,
    required_roles: Mapping[str, str | tuple[str, ...]],
) -> None:
    """Vérifie que les rôles requis sont assignés dans le dictionnaire.

    Args:
        data_dictionary: DataDictionary (ou dictionnaire sérialisé) décrivant
            les variables du jeu de données.
        required_roles: Correspondance ``nom_variable -> rôle(s) attendu(s)``.

    Raises:
        InvalidMethodInputError: Si le dictionnaire est absent, si une variable
            n'y figure pas ou si son rôle ne correspond pas au rôle attendu.
    """
    if data_dictionary is None:
        raise InvalidMethodInputError(
            "Les rôles des variables ne sont pas assignés : un dictionnaire de "
            "données est requis pour les méthodes de survie."
        )

    if isinstance(data_dictionary, Mapping):
        variables = data_dictionary.get("variables")
    else:
        variables = getattr(data_dictionary, "variables", None)
    if not isinstance(variables, Mapping):
        raise InvalidMethodInputError(
            "Le dictionnaire de données est invalide : attribut 'variables' absent."
        )

    for variable, expected_role in required_roles.items():
        if variable not in variables:
            raise InvalidMethodInputError(
                f"La variable '{variable}' est absente du dictionnaire de données ; "
                "son rôle ne peut pas être vérifié."
            )
        variable_meta = variables[variable]
        if isinstance(variable_meta, Mapping):
            actual_role = variable_meta.get("role")
        else:
            actual_role = getattr(variable_meta, "role", None)
        expected_roles = (
            (expected_role,) if isinstance(expected_role, str) else expected_role
        )
        if actual_role not in expected_roles:
            expected_label = " ou ".join(repr(role) for role in expected_roles)
            raise InvalidMethodInputError(
                f"Rôle non assigné ou invalide pour la variable '{variable}' : "
                f"rôle attendu {expected_label}, rôle observé {actual_role!r}. "
                "Assignez les rôles dans le dictionnaire de données avant l'analyse."
            )


def validate_survival_inputs(
    df: pd.DataFrame,
    duration: str,
    event: str,
    *,
    binary_event: bool = True,
    extra_columns: list[str] | None = None,
) -> None:
    """Valide les colonnes de durée et d'événement d'un jeu de données.

    Args:
        df: DataFrame contenant les données.
        duration: Nom de la colonne de durée.
        event: Nom de la colonne d'événement.
        binary_event: Si True, ``event`` doit contenir uniquement 0 et 1.
        extra_columns: Colonnes supplémentaires dont la présence est requise.

    Raises:
        InvalidMethodInputError: Si une colonne est absente ou contient des
            valeurs incompatibles avec la convention de survie.
    """
    required = [duration, event]
    if extra_columns:
        required.extend(extra_columns)
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise InvalidMethodInputError(f"Variables manquantes : {missing}")

    if not pd.api.types.is_numeric_dtype(df[duration]):
        raise InvalidMethodInputError(
            f"La variable durée '{duration}' doit être numérique."
        )

    if binary_event:
        observed = set(df[event].dropna().unique())
        if not observed.issubset({0, 1}):
            raise InvalidMethodInputError(
                f"La variable événement '{event}' doit contenir uniquement 0 et 1."
            )
    elif not pd.api.types.is_numeric_dtype(df[event]):
        raise InvalidMethodInputError(
            f"La variable d'événement '{event}' doit être numérique."
        )
