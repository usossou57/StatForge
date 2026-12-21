"""Tests T27.4 — corrections proposées pour nouveaux diagnostics."""

from __future__ import annotations

from app.agent.orchestrator import _suggest_correction, propose_correction
from app.diagnostics.models import DiagnosticFinding, Severity
from app.planner.models import AnalysisPlan


def _plan() -> AnalysisPlan:
    return AnalysisPlan(
        research_question="q",
        outcome_variable="y",
        predictor_variables=["x"],
        study_design="predictive",
        proposed_method="linear_regression",
        assumptions_to_check=[],
        rationale="r",
        confidence="high",
    )


def test_new_correction_rules() -> None:
    plan = _plan()
    cases = {
        "SEPARATION": "run_firth_logistic",
        "STRONG_MULTICOLLINEARITY": "remove_collinear_predictors",
        "HETEROSCEDASTICITY": "rerun_with_robust_covariance",
        "NON_NORMALITY": "consider_transform_or_nonparametric",
        "OUTLIERS_DETECTED": "winsorize_or_robust_regression",
    }
    for code, expected_action in cases.items():
        diag = DiagnosticFinding(code=code, severity=Severity.PROBABLE_ISSUE, message="m", details={})
        proposal = propose_correction([diag], plan)
        assert proposal is not None
        assert proposal["action"] == expected_action
        assert proposal["requires_confirmation"] is True
        assert proposal["triggered_by"] == code


def test_suggest_correction_alias() -> None:
    plan = _plan()
    diag = DiagnosticFinding(code="HETEROSCEDASTICITY", severity=Severity.CERTAIN_ISSUE, message="m", details={})
    assert _suggest_correction([diag], plan)["action"] == "rerun_with_robust_covariance"
