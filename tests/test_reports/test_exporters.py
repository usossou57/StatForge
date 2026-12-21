"""Tests T26.2/T26.3/T26.4 — exports rapports."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from app.reports.exporters import (
    escape_latex,
    export_notebook,
    export_quarto,
    export_report_docx,
    export_report_latex,
    export_report_pdf,
    export_table_docx,
    export_table_latex,
)
from app.reports.publication import PublicationTable
from app.results.models import AnalysisResult


def _result() -> AnalysisResult:
    return AnalysisResult(
        method="linear_regression",
        dataset_id="ds",
        variables={"y": {"role": "outcome"}, "x": {"role": "predictor"}},
        sample_size=42,
        preprocessing=["imputation"],
        estimates={"intercept": 1.0, "x": 2.5},
        standard_errors={"intercept": 0.1, "x": 0.5},
        confidence_intervals={"intercept": (0.8, 1.2), "x": (1.5, 3.5)},
        p_values={"intercept": 0.0001, "x": 0.02},
        model_metrics={"r2": 0.9},
        diagnostics=[],
        warnings=["Test warning % _ & #"],
        assumptions_checked=["linéarité"],
        generated_code="print('ok')",
        execution_log=[],
        software_versions={"python": "3.11"},
    )


def test_escape_latex() -> None:
    text = "100% _ & # $ {x} ~ ^ \\"
    escaped = escape_latex(text)
    assert r"\%" in escaped
    assert r"\_" in escaped
    assert r"\&" in escaped
    assert r"\#" in escaped
    assert r"\$" in escaped
    assert r"\{" in escaped
    assert r"\}" in escaped
    assert r"\textasciitilde{}" in escaped
    assert r"\textasciicircum{}" in escaped
    assert r"\textbackslash{}" in escaped


def test_export_table_latex_escapes_special_chars() -> None:
    table = PublicationTable(title="Titre %", headers=["A_B", "val"], rows=[["x&y", "10%"]], notes=["note #1"])
    tex = export_table_latex(table)
    assert "\\%" in tex
    assert "\\_" in tex
    assert "\\&" in tex
    assert "\\#" in tex
    assert "\\begin{tabular}" in tex


def test_export_report_latex_contains_sections() -> None:
    tex = export_report_latex(_result())
    assert "\\documentclass{article}" in tex
    assert "linear\\_regression" in tex
    assert "Test warning \\% \\_ \\& \\#" in tex


def test_export_docx_opens(tmp_path: Path) -> None:
    from docx import Document

    table = PublicationTable(title="T", headers=["A", "B"], rows=[["1", "2"]], notes=["note"])
    path = tmp_path / "table.docx"
    export_table_docx(table, path)
    doc = Document(str(path))
    assert doc.tables
    assert doc.tables[0].rows[0].cells[0].text == "A"

    report_path = tmp_path / "report.docx"
    export_report_docx(_result(), report_path)
    doc2 = Document(str(report_path))
    assert len(doc2.paragraphs) > 0


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="pdflatex non disponible")
def test_latex_compiles(tmp_path: Path) -> None:
    tex = export_report_latex(_result())
    tex_path = tmp_path / "report.tex"
    tex_path.write_text(tex, encoding="utf-8")
    proc = subprocess.run(["pdflatex", "-interaction=nonstopmode", tex_path.name], cwd=tmp_path, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stdout[-500:] + proc.stderr[-500:]
    assert (tmp_path / "report.pdf").exists()


def test_export_report_pdf(tmp_path: Path) -> None:
    out = tmp_path / "report.pdf"
    export_report_pdf(_result(), out)
    assert out.exists()
    assert out.stat().st_size > 1000


def test_export_notebook_valid(tmp_path: Path) -> None:
    import nbformat

    out = tmp_path / "report.ipynb"
    export_notebook([_result()], out)
    nb = nbformat.read(str(out), as_version=4)
    nbformat.validate(nb)
    # markdown + code per result, plus intro markdown
    assert len(nb.cells) == 3
    assert nb.cells[0].cell_type == "markdown"
    assert nb.cells[1].cell_type == "markdown"
    assert nb.cells[2].cell_type == "code"
    assert "linear_regression" in nb.cells[1].source
    assert "print('ok')" in nb.cells[2].source


def test_export_quarto(tmp_path: Path) -> None:
    out = tmp_path / "report.qmd"
    export_quarto([_result()], out)
    text = out.read_text(encoding="utf-8")
    assert "title:" in text
    assert "```python" in text
    assert "linear_regression" in text
