"""Tests T26.5 — rapport de projet multi-analyses."""

from __future__ import annotations

from pathlib import Path

from app.data.transform_log import TransformLog, TransformStep
from app.reports.generator import generate_project_report
from app.reproducibility.project import build_project_from_analysis, save_analysis
from app.results.models import AnalysisResult


def _result(method: str) -> AnalysisResult:
    return AnalysisResult(
        method=method,
        dataset_id="data.csv",
        variables={"y": {"role": "outcome", "name": "y"}, "x": {"role": "predictor", "name": "x"}},
        sample_size=50,
        preprocessing=[],
        estimates={"x": 1.2},
        standard_errors={"x": 0.2},
        confidence_intervals={"x": (0.8, 1.6)},
        p_values={"x": 0.01},
        model_metrics={"r2": 0.5},
        diagnostics=[],
        warnings=["warn"],
        assumptions_checked=["linéarité"],
        generated_code="print('ok')",
        execution_log=[],
        software_versions={"python": "3.11"},
    )


def test_generate_project_report_html_and_markdown(tmp_path: Path) -> None:
    p1 = build_project_from_analysis(_result("linear_regression"), research_question="Q1", dataset_name="d.csv", dataset_rows=50, dataset_columns=2, project_id="a1")
    p2 = build_project_from_analysis(_result("logistic_regression"), research_question="Q2", dataset_name="d.csv", dataset_rows=50, dataset_columns=2, project_id="a2")
    save_analysis(p1, str(tmp_path))
    save_analysis(p2, str(tmp_path))

    log = TransformLog()
    log.add(TransformStep(step_id="s1", operation="dropna", params={}, columns_in=["x"], columns_out=["x"], n_rows_before=60, n_rows_after=50, code="df = df.dropna()"))
    (tmp_path / "transform_log.json").write_text(log.to_json(), encoding="utf-8")

    html = generate_project_report(str(tmp_path), ["a1", "a2"], output_format="html")
    assert "Rapport de projet StatForge" in html
    assert "a1" in html
    assert "linear_regression" in html
    assert "Journal des transformations" in html
    assert "dropna" in html

    md = generate_project_report(str(tmp_path), ["a1", "a2"], output_format="markdown")
    assert "# Rapport de projet StatForge" in md
    assert "Q2" in md
    assert "dropna" in md
