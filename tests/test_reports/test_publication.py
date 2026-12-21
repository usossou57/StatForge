"""Tests T26.1 — tableaux de publication."""

from __future__ import annotations

from app.reports.publication import (
    PublicationTable,
    build_comparison_table,
    build_descriptive_table,
    build_regression_table,
    format_p_value,
    significance_stars,
)
from app.results.models import AnalysisResult


def _make_result(method: str, estimates: dict, se=None, p=None, n=100) -> AnalysisResult:
    return AnalysisResult(
        method=method,
        dataset_id="ds",
        variables={},
        sample_size=n,
        preprocessing=[],
        estimates=estimates,
        standard_errors=se or {},
        confidence_intervals={},
        p_values=p or {},
        model_metrics={},
        diagnostics=[],
        warnings=[],
        assumptions_checked=[],
        generated_code="",
        execution_log=[],
        software_versions={},
    )


def test_formatting_rules() -> None:
    assert format_p_value(0.0002) == "< 0,001"
    assert format_p_value(0.0234) == "0,023"
    assert significance_stars(0.0001) == "***"
    assert significance_stars(0.009) == "**"
    assert significance_stars(0.04) == "*"
    assert significance_stars(0.2) == ""


def test_build_regression_table() -> None:
    r1 = _make_result("ols", {"intercept": 1.0, "x": 2.5}, se={"intercept": 0.1, "x": 0.5}, p={"intercept": 0.0001, "x": 0.02}, n=120)
    r2 = _make_result("ols2", {"intercept": 0.8, "x": 2.0, "z": -1.0}, se={"intercept": 0.2, "x": 0.4, "z": 0.3}, p={"intercept": 0.01, "x": 0.2, "z": 0.001}, n=90)
    table = build_regression_table([r1, r2])
    assert isinstance(table, PublicationTable)
    assert table.headers[0] == "Variable"
    assert len(table.headers) == 3
    # x row
    x_row = next(r for r in table.rows if r[0] == "x")
    assert "***" not in x_row[1]
    assert "*" in x_row[1]
    assert "2,500" in x_row[1]
    # z only in second
    z_row = next(r for r in table.rows if r[0] == "z")
    assert z_row[1] == ""
    assert "< 0,001" not in z_row[2]  # p shown via stars in cell? no, p not in cell text except stars
    assert "***" in z_row[2]
    # N row
    assert table.rows[-1][0] == "N"
    assert table.rows[-1][1] == "120"


def test_build_descriptive_table_from_estimates() -> None:
    r = _make_result("desc", {"mean_age": 42.3, "n": 10})
    table = build_descriptive_table(r)
    assert table.headers == ["Indicateur", "Valeur"]
    assert ["mean_age", "42,300"] in table.rows


def test_build_comparison_table() -> None:
    r1 = _make_result("a", {"x": 1.0}, n=10)
    r2 = _make_result("b", {"x": 2.0}, n=20)
    table = build_comparison_table([r1, r2])
    assert table.headers[0] == "Méthode"
    assert table.rows[0][0] == "a"
    assert table.rows[1][1] == "20"
