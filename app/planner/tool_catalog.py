"""Catalogue compact des méthodes pour le planner V2 (T27.1).

Le LLM reçoit d'abord un catalogue compact (pas 50 schémas complets),
puis uniquement le schéma détaillé de la méthode choisie.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from app.data.models import DataDictionary
from app.statistics.registry import list_methods


def _infer_column_type(series: pd.Series, var: Any | None = None) -> str:
    if var is not None:
        if getattr(var, "dtype", None) == "numeric" or getattr(var, "semantic_type", None) in {"continuous", "count"}:
            return "quantitative"
        if getattr(var, "semantic_type", None) == "binary":
            return "binary"
        if getattr(var, "dtype", None) in {"categorical", "text"} or getattr(var, "semantic_type", None) in {"ordinal"}:
            return "categorical"
    if pd.api.types.is_numeric_dtype(series):
        return "quantitative"
    return "categorical"


def build_compact_catalog(
    df: pd.DataFrame | None = None,
    data_dictionary: DataDictionary | None = None,
    *,
    family: str | None = None,
) -> list[dict[str, Any]]:
    """Construit un catalogue compact des méthodes disponibles.

    Une entrée par méthode (id, label, family, variables requises, prérequis),
    filtrée sur les variables présentes quand df/dictionnaire sont fournis.
    """
    methods = list_methods(family=family)
    available_types: set[str] = set()
    n_rows = None

    if df is not None:
        n_rows = len(df)
        for col in df.columns:
            var = data_dictionary.variables.get(col) if data_dictionary is not None else None
            t = _infer_column_type(df[col], var)
            available_types.add(t)
            if t == "binary":
                available_types.add("categorical")
    elif data_dictionary is not None:
        n_rows = data_dictionary.n_rows
        for var in data_dictionary.variables.values():
            dtype = getattr(var, "dtype", None)
            sem = getattr(var, "semantic_type", None)
            if dtype == "numeric" or sem in {"continuous", "count"}:
                available_types.add("quantitative")
            if sem == "binary":
                available_types.add("binary")
                available_types.add("categorical")
            if dtype in {"categorical", "text"} or sem in {"ordinal"}:
                available_types.add("categorical")

    catalog: list[dict[str, Any]] = []
    for spec in methods:
        # basic filter: if we know available types, keep method when it can potentially apply
        if available_types:
            outcome_ok = not spec.outcome_types or any(t in available_types or t in {"any"} for t in spec.outcome_types)
            predictor_ok = not spec.predictor_types or any(t in available_types or t in {"any"} for t in spec.predictor_types)
            if not (outcome_ok and predictor_ok):
                continue
        if n_rows is not None and spec.min_sample_size and n_rows < spec.min_sample_size:
            # keep but mark; do not hide completely
            prereq_note = f"n_min={spec.min_sample_size} (dataset n={n_rows})"
        else:
            prereq_note = f"n_min={spec.min_sample_size}" if spec.min_sample_size else "aucun"

        catalog.append(
            {
                "method_id": spec.method_id,
                "label": spec.label_fr,
                "family": spec.family,
                "outcome_types": list(spec.outcome_types),
                "predictor_types": list(spec.predictor_types),
                "prerequisites": prereq_note,
                "engine": spec.engine,
            }
        )

    # stable order
    catalog.sort(key=lambda x: (str(x["family"]), str(x["method_id"])))
    return catalog


def get_tool_spec(method_id: str) -> dict[str, Any] | None:
    """Retourne le schéma détaillé d'une seule méthode (compat)."""
    from app.agent.tools import get_tool_schema

    return get_tool_schema(method_id)
