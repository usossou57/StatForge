"""Exports de rapports (Word/LaTeX/PDF/notebook) - Phase 26."""

from __future__ import annotations

from pathlib import Path

from app.errors import DependencyMissingError, InvalidMethodInputError
from app.reports.publication import PublicationTable, build_regression_table
from app.results.models import AnalysisResult

_LATEX_SPECIALS = {
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def escape_latex(text: str) -> str:
    """Échappe les caractères spéciaux LaTeX."""
    if not isinstance(text, str):
        text = str(text)
    out = text.replace("\\", "\x00")
    for char, repl in _LATEX_SPECIALS.items():
        out = out.replace(char, repl)
    out = out.replace("\x00", r"\textbackslash{}")
    return out


def export_table_latex(table: PublicationTable) -> str:
    """Exporte un PublicationTable en LaTeX (tabular)."""
    if not isinstance(table, PublicationTable):
        raise InvalidMethodInputError("Le paramètre 'table' doit être un PublicationTable.")
    cols = "l" * len(table.headers) if table.headers else "l"
    lines = ["\\begin{table}[htbp]", "\\centering", f"\\caption{{{escape_latex(table.title)}}}", f"\\begin{{tabular}}{{{cols}}}", "\\hline"]
    if table.headers:
        lines.append(" & ".join(escape_latex(h) for h in table.headers) + r" \\")
        lines.append("\\hline")
    for row in table.rows:
        lines.append(" & ".join(escape_latex(str(cell)) for cell in row) + r" \\")
    lines.append("\\hline")
    lines.append("\\end{tabular}")
    if table.notes:
        notes = " ".join(escape_latex(n) for n in table.notes)
        lines.append(f"\\caption*{{\\small {notes}}}")
    lines.append("\\end{table}")
    return "\n".join(lines)


def export_report_latex(result: AnalysisResult) -> str:
    """Exporte un résultat d'analyse en document LaTeX simple."""
    if not isinstance(result, AnalysisResult):
        raise InvalidMethodInputError("Le paramètre 'result' doit être un AnalysisResult.")
    table = build_regression_table([result]) if result.estimates else PublicationTable(
        title="Résultat", headers=["Champ", "Valeur"], rows=[["Méthode", result.method], ["N", str(result.sample_size)]], notes=[]
    )
    body = export_table_latex(table)
    warnings = "\n".join(f"\\item {escape_latex(w)}" for w in result.warnings)
    diagnostics = "\n".join(f"\\item {escape_latex(d.code)}: {escape_latex(d.message)}" for d in result.diagnostics)
    return "\n".join([
        "\\documentclass{article}",
        "\\usepackage[utf8]{inputenc}",
        "\\usepackage[T1]{fontenc}",
        "\\usepackage{booktabs}",
        "\\usepackage{caption}",
        "\\begin{document}",
        f"\\section*{{Rapport d'analyse --- {escape_latex(result.method)}}}",
        f"Dataset: {escape_latex(str(result.dataset_id))} \\\\",
        f"N: {result.sample_size}",
        body,
        "\\subsection*{Avertissements}",
        "\\begin{itemize}" + ("\n" + warnings if warnings else "\n\\item Aucun"),
        "\\end{itemize}",
        "\\subsection*{Diagnostics}",
        "\\begin{itemize}" + ("\n" + diagnostics if diagnostics else "\n\\item Aucun"),
        "\\end{itemize}",
        "\\end{document}",
    ])


def export_table_docx(table: PublicationTable, path: str | Path) -> str:
    """Exporte un PublicationTable en fichier Word (.docx)."""
    try:
        from docx import Document
    except ImportError as exc:
        raise DependencyMissingError(
            "python-docx est requis pour l'export Word. Installez-le avec : uv add --optional reporting python-docx"
        ) from exc
    if not isinstance(table, PublicationTable):
        raise InvalidMethodInputError("Le paramètre 'table' doit être un PublicationTable.")

    doc = Document()
    doc.add_heading(table.title, level=1)
    n_cols = len(table.headers) if table.headers else (len(table.rows[0]) if table.rows else 1)
    t = doc.add_table(rows=1, cols=n_cols)
    t.style = "Light List Accent 1"
    if table.headers:
        hdr_cells = t.rows[0].cells
        for i, h in enumerate(table.headers):
            hdr_cells[i].text = str(h)
    for row in table.rows:
        row_cells = t.add_row().cells
        for i, cell in enumerate(row):
            if i < len(row_cells):
                row_cells[i].text = str(cell)
    for note in table.notes:
        doc.add_paragraph(note)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    return str(out)


def export_report_docx(result: AnalysisResult, path: str | Path) -> str:
    """Exporte un rapport d'analyse en Word (.docx)."""
    try:
        from docx import Document
    except ImportError as exc:
        raise DependencyMissingError(
            "python-docx est requis pour l'export Word. Installez-le avec : uv add --optional reporting python-docx"
        ) from exc
    if not isinstance(result, AnalysisResult):
        raise InvalidMethodInputError("Le paramètre 'result' doit être un AnalysisResult.")

    doc = Document()
    doc.add_heading(f"Rapport d'analyse — {result.method}", level=0)
    doc.add_paragraph(f"Dataset : {result.dataset_id}")
    doc.add_paragraph(f"Taille d'échantillon : {result.sample_size}")

    table = build_regression_table([result]) if result.estimates else None
    if table is not None:
        doc.add_heading("Résultats", level=1)
        n_cols = len(table.headers)
        t = doc.add_table(rows=1, cols=n_cols)
        t.style = "Light List Accent 1"
        for i, h in enumerate(table.headers):
            t.rows[0].cells[i].text = str(h)
        for row in table.rows:
            row_cells = t.add_row().cells
            for i, cell in enumerate(row):
                if i < len(row_cells):
                    row_cells[i].text = str(cell)
        for note in table.notes:
            doc.add_paragraph(note)

    if result.warnings:
        doc.add_heading("Avertissements", level=1)
        for w in result.warnings:
            doc.add_paragraph(w, style="List Bullet")
    if result.diagnostics:
        doc.add_heading("Diagnostics", level=1)
        for d in result.diagnostics:
            doc.add_paragraph(f"[{d.severity.value}] {d.code}: {d.message}", style="List Bullet")
    if result.generated_code:
        doc.add_heading("Code reproductible", level=1)
        doc.add_paragraph(result.generated_code)

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    return str(out)


def export_report_pdf(result: AnalysisResult, path: str | Path) -> str:
    """Exporte un rapport en PDF via HTML -> WeasyPrint (import paresseux)."""
    if not isinstance(result, AnalysisResult):
        raise InvalidMethodInputError("Le paramètre 'result' doit être un AnalysisResult.")
    try:
        from weasyprint import HTML  # type: ignore[import-not-found]
    except Exception as exc:
        raise DependencyMissingError(
            "WeasyPrint est requis pour l'export PDF. "
            "Installez-le avec : uv add --optional reporting weasyprint "
            "et les libs système : sudo apt install -y libpango-1.0-0 libpangoft2-1.0-0"
        ) from exc

    # simple HTML rendering
    from app.reports.generator import generate_report

    html = generate_report(result, output_format="html")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        HTML(string=html).write_pdf(str(out))
    except Exception as exc:
        raise DependencyMissingError(
            "Échec de génération PDF via WeasyPrint. "
            "Vérifiez les dépendances système : sudo apt install -y libpango-1.0-0 libpangoft2-1.0-0"
        ) from exc
    return str(out)
