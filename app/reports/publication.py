"""Tableaux de publication (Phase 26 T26.1).

Le formatage (p-values, décimales, étoiles) est défini en code, jamais par un LLM.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.errors import InvalidMethodInputError
from app.results.models import AnalysisResult


@dataclass
class PublicationTable:
    """Tableau formaté prêt pour export/publication."""

    title: str
    headers: list[str]
    rows: list[list[str]]  # cellules déjà formatées (texte)
    notes: list[str] = field(default_factory=list)


def format_p_value(p: float | None) -> str:
    """Formate une p-value selon des règles APA simples."""
    if p is None:
        return ""
    try:
        val = float(p)
    except (TypeError, ValueError):
        return str(p)
    if math.isnan(val):
        return ""
    if val < 0:
        return ""
    if val < 0.001:
        return "< 0,001"
    return f"{val:.3f}".replace(".", ",")


def format_number(value: float | None, decimals: int = 3) -> str:
    """Formate un nombre avec décimales fixes."""
    if value is None:
        return ""
    try:
        val = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(val):
        return ""
    return f"{val:.{decimals}f}".replace(".", ",")


def significance_stars(p: float | None) -> str:
    """Étoiles de significativité (optionnelles, code déterministe)."""
    if p is None:
        return ""
    try:
        val = float(p)
    except (TypeError, ValueError):
        return ""
    if val <= 0.001:
        return "***"
    if val <= 0.01:
        return "**"
    if val <= 0.05:
        return "*"
    return ""


def _validate_style(style: str) -> str:
    style_norm = style.strip().lower()
    if style_norm not in {"apa"}:
        raise InvalidMethodInputError(f"Style non supporté : '{style}'. Styles disponibles : apa.")
    return style_norm


def _result_label(result: AnalysisResult, index: int) -> str:
    return f"{result.method} ({index + 1})"


def build_regression_table(results: list[AnalysisResult], style: str = "apa") -> PublicationTable:
    """Construit un tableau de régression type publication."""
    _validate_style(style)
    if not isinstance(results, list) or not results:
        raise InvalidMethodInputError("Le paramètre 'results' doit contenir au moins un AnalysisResult.")

    # Collect term names preserving order of first appearance
    terms: list[str] = []
    seen: set[str] = set()
    for res in results:
        for name in res.estimates:
            if name not in seen:
                seen.add(name)
                terms.append(name)

    headers = ["Variable"] + [_result_label(res, i) for i, res in enumerate(results)]
    rows: list[list[str]] = []
    for term in terms:
        row = [term]
        for res in results:
            if term not in res.estimates:
                row.append("")
                continue
            est = res.estimates.get(term)
            se = res.standard_errors.get(term)
            p = res.p_values.get(term)
            stars = significance_stars(p)
            if se is not None:
                cell = f"{format_number(est)} ({format_number(se)}){stars}"
            else:
                cell = f"{format_number(est)}{stars}"
            row.append(cell)
        rows.append(row)

    # add n row
    n_row = ["N"]
    for res in results:
        n_row.append(str(res.sample_size))
    rows.append(n_row)

    notes = [
        "Cellules : estimation (erreur standard).",
        "* p < 0,05 ; ** p < 0,01 ; *** p < 0,001.",
    ]
    return PublicationTable(title="Tableau de régression", headers=headers, rows=rows, notes=notes)


def build_descriptive_table(result: AnalysisResult, style: str = "apa") -> PublicationTable:
    """Construit un tableau descriptif à partir d'un AnalysisResult."""
    _validate_style(style)
    if not isinstance(result, AnalysisResult):
        raise InvalidMethodInputError("Le paramètre 'result' doit être un AnalysisResult.")

    # Prefer explicit tables in model_metrics
    tables = result.model_metrics.get("tables") if isinstance(result.model_metrics, dict) else None
    if isinstance(tables, dict):
        # pick first table that is a list of dicts
        for name, table in tables.items():
            if isinstance(table, list) and table and isinstance(table[0], dict):
                headers = list(table[0].keys())
                rows = []
                for rec in table:
                    rows.append([_format_cell(rec.get(h)) for h in headers])
                return PublicationTable(
                    title=f"Statistiques descriptives ({name})",
                    headers=[str(h) for h in headers],
                    rows=rows,
                    notes=[f"Source : model_metrics.tables.{name}"],
                )

    # Fallback: estimates as key/value
    headers = ["Indicateur", "Valeur"]
    rows = [[str(k), _format_cell(v)] for k, v in result.estimates.items()]
    if not rows:
        rows = [["N", str(result.sample_size)]]
    return PublicationTable(
        title="Statistiques descriptives",
        headers=headers,
        rows=rows,
        notes=[f"Méthode : {result.method}"],
    )


def build_comparison_table(results: list[AnalysisResult], style: str = "apa") -> PublicationTable:
    """Construit un tableau comparatif de plusieurs analyses."""
    _validate_style(style)
    if not isinstance(results, list) or not results:
        raise InvalidMethodInputError("Le paramètre 'results' doit contenir au moins un AnalysisResult.")

    headers = ["Méthode", "N", "Indicateurs principaux", "Avertissements"]
    rows: list[list[str]] = []
    for res in results:
        # pick a few main estimates
        main = list(res.estimates.items())[:4]
        main_text = "; ".join(f"{k}={_format_cell(v)}" for k, v in main) if main else ""
        warn_count = str(len(res.warnings))
        rows.append([res.method, str(res.sample_size), main_text, warn_count])
    return PublicationTable(
        title="Comparaison des analyses",
        headers=headers,
        rows=rows,
        notes=["Indicateurs principaux : jusqu'à 4 premières estimations."],
    )


def _format_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        # integer-like
        if value.is_integer() and abs(value) < 1e9:
            return str(int(value))
        return format_number(value)
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (list, tuple)):
        return ", ".join(_format_cell(v) for v in value)
    return str(value)
