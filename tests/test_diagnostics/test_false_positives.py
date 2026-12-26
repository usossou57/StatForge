"""T31.2 — Audit faux positifs diagnostics (baseline sur 10 jeux propres)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from app.diagnostics.checks import check_multicollinearity, check_sample_size
from app.diagnostics.models import Severity


CLEAN_FILES = sorted(Path("tests/fixtures/clean").glob("clean_*.csv"))


def _is_problem(d):
    sev = getattr(d, "severity", None)
    return sev in {Severity.CERTAIN_ISSUE, Severity.PROBABLE_ISSUE}


@pytest.mark.parametrize("path", CLEAN_FILES, ids=lambda p: p.stem)
def test_clean_datasets_no_false_positive_multicollinearity(path: Path) -> None:
    df = pd.read_csv(path)
    diags = check_multicollinearity(df, ["x1", "x2", "x3"])
    problems = [d for d in diags if _is_problem(d)]
    assert problems == []


@pytest.mark.parametrize("path", CLEAN_FILES, ids=lambda p: p.stem)
def test_clean_datasets_no_false_positive_sample_size(path: Path) -> None:
    df = pd.read_csv(path)
    diags = check_sample_size(df=df, method="linear_regression", n_predictors=3)
    problems = [d for d in diags if _is_problem(d)]
    assert problems == []
