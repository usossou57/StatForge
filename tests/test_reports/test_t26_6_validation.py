"""T26.6 — tests de validation reporting (formats relus)."""

from __future__ import annotations

from pathlib import Path

import nbformat
from docx import Document

from app.reports.exporters import (
    export_notebook,
    export_quarto,
    export_report_docx,
    export_report_latex,
    export_report_pdf,
    export_table_docx,
    export_table_latex,
)
from app.reports.publication import PublicationTable, build_regression_table
from app.results.models import AnalysisResult


def _result(method: str, family: str) -> AnalysisResult:
    return AnalysisResult(
        method=method,
        dataset_id=f"{family}.csv",
        variables={"y": {"role": "outcome"}, "x": {"role": "predictor"}},
        sample_size=100,
        preprocessing=["check"],
        estimates={"intercept": 1.0, "x": 0.5},
        standard_errors={"intercept": 0.1, "x": 0.05},
        confidence_intervals={"intercept": (0.8, 1.2), "x": (0.4, 0.6)},
        p_values={"intercept": 0.001, "x": 0.04},
        model_metrics={"family": family},
        diagnostics=[],
        warnings=[f"warning {family} % _ & #"],
        assumptions_checked=["hypothèse A"],
        generated_code=f"# code for {method}\nprint('{method}')",
        execution_log=[f"ran {method}"],
        software_versions={"python": "3.11"},
    )


def test_docx_reopens_latex_escapes_notebook_valid(tmp_path: Path) -> None:
    # DOCX relecture
    table = PublicationTable(title="T", headers=["A", "B"], rows=[["1", "2%"]], notes=["n"])
    docx_path = tmp_path / "t.docx"
    export_table_docx(table, docx_path)
    doc = Document(str(docx_path))
    assert doc.tables[0].cell(0, 0).text == "A"

    # LaTeX escapes
    tex = export_table_latex(PublicationTable(title="T%_", headers=["A&B"], rows=[["#x", "100%"]], notes=["$note"]))
    assert r"\%" in tex
    assert r"\_" in tex
    assert r"\&" in tex
    assert r"\#" in tex

    # notebook valid
    nb_path = tmp_path / "r.ipynb"
    export_notebook([_result("linear_regression", "regression")], nb_path)
    nb = nbformat.read(str(nb_path), as_version=4)
    nbformat.validate(nb)


def test_four_formats_for_five_method_families(tmp_path: Path) -> None:
    results = [
        _result("linear_regression", "regression"),
        _result("logistic_regression", "classification"),
        _result("kaplan_meier", "survival"),
        _result("arima", "timeseries"),
        _result("ml_supervised", "ml"),
    ]

    # HTML/PDF/docx/notebook for each
    for i, res in enumerate(results):
        docx = tmp_path / f"{i}.docx"
        export_report_docx(res, docx)
        Document(str(docx))  # re-open

        tex = export_report_latex(res)
        assert "\\begin{document}" in tex
        assert r"\%" in tex  # warnings contain %

        pdf = tmp_path / f"{i}.pdf"
        export_report_pdf(res, pdf)
        assert pdf.exists() and pdf.stat().st_size > 1000

    nb_path = tmp_path / "all.ipynb"
    export_notebook(results, nb_path)
    nb = nbformat.read(str(nb_path), as_version=4)
    nbformat.validate(nb)
    assert len(nb.cells) == 1 + 2 * len(results)

    qmd = tmp_path / "all.qmd"
    export_quarto(results, qmd)
    text = qmd.read_text(encoding="utf-8")
    assert text.count("```python") == 5

    # also regression table renders
    table = build_regression_table(results[:2])
    assert table.headers[0] == "Variable"
