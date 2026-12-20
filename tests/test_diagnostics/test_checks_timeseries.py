"""Tests diagnostics des séries temporelles (Phase 22)."""

from __future__ import annotations

from types import SimpleNamespace

from app.diagnostics.checks_timeseries import (
    check_exponential_smoothing_convergence,
)
from app.diagnostics.models import Severity


def test_convergence_diagnostic_silent_when_converged() -> None:
    fit = SimpleNamespace(mle_retvals={"converged": True, "status": 0})
    assert check_exponential_smoothing_convergence(fit) == []


def test_convergence_diagnostic_certain_issue_when_failed() -> None:
    fit = SimpleNamespace(mle_retvals={"converged": False, "status": 2})
    findings = check_exponential_smoothing_convergence(fit)
    assert len(findings) == 1
    finding = findings[0]
    assert finding.code == "NONCONVERGENCE"
    assert finding.severity == Severity.CERTAIN_ISSUE
    assert finding.details["converged"] is False
    assert finding.details["status"] == "2"


def test_convergence_diagnostic_probable_issue_on_warning() -> None:
    fit = SimpleNamespace(mle_retvals={"success": True})
    findings = check_exponential_smoothing_convergence(
        fit, optimization_warnings=["Optimization failed to converge."]
    )
    assert len(findings) == 1
    finding = findings[0]
    assert finding.code == "NONCONVERGENCE"
    assert finding.severity == Severity.PROBABLE_ISSUE
    assert finding.details["warnings"] == ["Optimization failed to converge."]


def test_convergence_diagnostic_with_non_dict_retvals_failed() -> None:
    fit = SimpleNamespace(mle_retvals=SimpleNamespace(success=False, status=1))
    findings = check_exponential_smoothing_convergence(fit)
    assert len(findings) == 1
    assert findings[0].code == "NONCONVERGENCE"
    assert findings[0].severity == Severity.CERTAIN_ISSUE
