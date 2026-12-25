"""Catalogue compact des méthodes pour l'IA (T27.1).

Expose une vue compacte du registre, filtrée sur le contexte des données,
sans envoyer de données brutes au LLM.
"""

from __future__ import annotations

from typing import Any

from app.data.models import DataDictionary
from app.statistics.registry import list_methods


def _available_types_from_dictionary(data_dictionary: DataDictionary) -> set[str]:
    types: set[str] = set()
    for var in data_dictionary.variables.values():
        dtype = getattr(var, "dtype", None)
        sem = getattr(var, "semantic_type", None)
        if dtype == "numeric" or sem in {"continuous", "count"}:
            types.add("quantitative")
            types.add("numeric")
            types.add("continuous")
        if sem == "binary":
            types.add("binary")
            types.add("binaire")
            types.add("categorical")
        if dtype in {"categorical", "text"} or sem in {"ordinal"}:
            types.add("categorical")
            types.add("catégorielle")
            types.add("categorielle")
        if sem == "ordinal":
            types.add("ordinal")
        if sem == "count":
            types.add("count")
        if sem in {"duration", "time_to_event", "survival_time"}:
            types.add("duration")
            types.add("time_to_event")
    # compat: certaines méthodes utilisent des libellés FR
    if "quantitative" in types:
        types.add("continuous")
    return types


def _extra_available(extra: str | None, available_extras: set[str] | None) -> bool:
    if extra is None:
        return True
    if available_extras is None:
        # if not specified, be permissive (method is registered => import already succeeded)
        return True
    return extra in available_extras


def get_method_catalog(
    data_dictionary: DataDictionary,
    families: list[str] | None = None,
    available_extras: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Retourne un catalogue compact des méthodes compatibles.

    Filtre sur familles demandées, types de variables, taille d'échantillon
    et extras disponibles. Les méthodes incompatibles/indisponibles sont
    absentes (pas d'erreur).
    """
    available_types = _available_types_from_dictionary(data_dictionary)
    n_rows = data_dictionary.n_rows
    catalog: list[dict[str, Any]] = []

    methods = []
    if families:
        for family in families:
            methods.extend(list_methods(family=family))
        # dedupe preserving order
        seen = set()
        deduped = []
        for spec in methods:
            if spec.method_id in seen:
                continue
            seen.add(spec.method_id)
            deduped.append(spec)
        methods = deduped
    else:
        methods = list_methods()

    for spec in methods:
        if not _extra_available(spec.extra, available_extras):
            continue
        if spec.min_sample_size and n_rows < spec.min_sample_size:
            continue
        if available_types:
            outcome_ok = not spec.outcome_types or any(
                t in available_types or t == "any" for t in spec.outcome_types
            )
            predictor_ok = not spec.predictor_types or any(
                t in available_types or t == "any" for t in spec.predictor_types
            )
            if not (outcome_ok and predictor_ok):
                continue

        catalog.append(
            {
                "method_id": spec.method_id,
                "label_fr": spec.label_fr,
                "family": spec.family,
                "assumptions": list(spec.assumptions)[:3],
                "engine": spec.engine,
            }
        )

    catalog.sort(key=lambda x: (str(x["family"]), str(x["method_id"])))
    return catalog
