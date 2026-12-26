#!/usr/bin/env python3
"""Génère docs/methods.md depuis le registre (T31.3)."""

from __future__ import annotations

from pathlib import Path

from app.statistics.registry import list_methods


def render() -> str:
    methods = list_methods()
    lines: list[str] = []
    lines.append("# Catalogue des méthodes (généré)")
    lines.append("")
    lines.append("> Généré depuis `app.statistics.registry.list_methods()`.")
    lines.append("")
    lines.append("## Méthodes")
    lines.append("")
    lines.append("| method_id | Famille | Label FR | Extra | Référence Python | Référence R | Hypothèses |")
    lines.append("|---|---|---|---|---|---|---|")
    for m in methods:
        assumptions = "; ".join(m.assumptions) if m.assumptions else ""
        lines.append(
            f"| {m.method_id} | {m.family} | {m.label_fr} | {m.extra or ''} | {m.reference_impl} | {m.r_reference or ''} | {assumptions} |"
        )
    lines.append("")
    lines.append("## Installation par extras")
    lines.append("")
    lines.append("Utiliser `uv add --optional <extra> ...` selon le besoin (voir `pyproject.toml`).")
    lines.append("")
    lines.append("## Limites connues")
    lines.append("")
    lines.append("- Les performances dépendent de la taille des données (voir `docs/performance-limits.md`).")
    lines.append("- Certaines méthodes nécessitent des dépendances optionnelles/R.")
    lines.append("")
    lines.append("## Périmètre exclu")
    lines.append("")
    lines.append("- Pas de deep learning, GPU, calcul distribué.")
    lines.append("- Pas de certification scientifique/réglementaire automatique.")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    out = Path("docs/methods.md")
    out.write_text(render(), encoding="utf-8")
    print(f"written {out} ({len(list_methods())} methods)")


if __name__ == "__main__":
    main()
