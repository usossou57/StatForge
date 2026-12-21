"""Méthodes de variance pour enquêtes (Phase 23 T23.5).

Prend en charge trois approches de calcul de variance pour les estimations
pondérées :

- ``taylor`` (défaut) : linéarisation de Taylor, calculée directement par
  ``survey::svymean`` / ``survey::svytotal`` sur le plan de sondage ;
- ``bootstrap`` : bootstrap par poids répliqués via
  ``survey::as.svrepdesign(type = "bootstrap")`` ;
- ``jackknife`` : jackknife par poids répliqués via
  ``survey::as.svrepdesign(type = "JKn")`` pour les plans stratifiés, ou
  ``type = "JK1"`` pour les plans non stratifiés.

Le paramètre ``variance_method`` est explicite : l'appelant doit choisir la
méthode (la valeur par défaut est ``"taylor"`` pour préserver la compatibilité).
"""

from __future__ import annotations

from typing import Any

from app.errors import InvalidMethodInputError

SUPPORTED_VARIANCE_METHODS = ("taylor", "bootstrap", "jackknife")
DEFAULT_VARIANCE_METHOD = "taylor"
DEFAULT_BOOTSTRAP_REPLICATES = 200


def normalize_variance_method(value: Any) -> str:
    """Normalise et valide le nom de méthode de variance."""
    if not isinstance(value, str) or not value.strip():
        raise InvalidMethodInputError(
            "Le paramètre 'variance_method' doit être une chaîne non vide "
            f"({', '.join(SUPPORTED_VARIANCE_METHODS)})."
        )
    normalized = value.strip().lower()
    aliases = {
        "taylor": "taylor",
        "linearisation": "taylor",
        "linearization": "taylor",
        "bootstrap": "bootstrap",
        "jackknife": "jackknife",
        "jk": "jackknife",
    }
    resolved = aliases.get(normalized)
    if resolved is None:
        raise InvalidMethodInputError(
            f"Méthode de variance non supportée : '{value}'. Choisir : "
            f"{', '.join(SUPPORTED_VARIANCE_METHODS)}."
        )
    return resolved


def normalize_replicates(
    replicates: Any,
    *,
    variance_method: str,
) -> int | None:
    """Valide le nombre de répliques pour les méthodes par poids répliqués."""
    if variance_method == "taylor":
        if replicates is None:
            return None
        raise InvalidMethodInputError(
            "Le paramètre 'replicates' ne s'applique qu'aux méthodes "
            "'bootstrap' et 'jackknife'."
        )

    if variance_method == "jackknife":
        if replicates is None:
            return None
        if isinstance(replicates, bool) or not isinstance(replicates, int):
            raise InvalidMethodInputError(
                "Le paramètre 'replicates' doit être un entier >= 2."
            )
        if replicates < 2:
            raise InvalidMethodInputError(
                "Le paramètre 'replicates' doit être un entier >= 2."
            )
        return int(replicates)

    # bootstrap
    if replicates is None:
        return DEFAULT_BOOTSTRAP_REPLICATES
    if isinstance(replicates, bool) or not isinstance(replicates, int):
        raise InvalidMethodInputError(
            "Le paramètre 'replicates' doit être un entier >= 2."
        )
    if replicates < 2:
        raise InvalidMethodInputError(
            "Le paramètre 'replicates' doit être un entier >= 2."
        )
    return int(replicates)


def build_variance_spec(
    variance_method: Any = DEFAULT_VARIANCE_METHOD,
    replicates: Any = None,
) -> dict[str, Any]:
    """Construit une spécification de variance sérialisable et validée."""
    method = normalize_variance_method(variance_method)
    reps = normalize_replicates(replicates, variance_method=method)
    spec: dict[str, Any] = {"method": method}
    if reps is not None:
        spec["replicates"] = reps
    return spec
