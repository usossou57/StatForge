"""T30.2 — compatibilité format projet (relecture + rejeu)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from app.reproducibility.project import AnalysisProject, load_project, replay_analysis
from app.results.models import AnalysisResult


FIXTURE = Path("tests/compat/fixtures/project_v2_demo.json")


def test_demo_project_fixture_is_readable() -> None:
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    project = AnalysisProject.from_dict(data)
    assert project.project_id == "compat_demo_lr"
    assert project.proposed_method == "linear_regression"
    assert project.outcome_variable == "y"
    assert project.predictor_variables == ["x"]
    assert project.software_versions == {"python": "3.11"}

    loaded = load_project(str(FIXTURE))
    assert loaded.project_id == project.project_id
    assert loaded.method == "linear_regression"


def test_demo_project_fixture_replays() -> None:
    project = load_project(str(FIXTURE))
    # synthetic data (no raw data stored in project, by design)
    df = pd.DataFrame({"x": list(range(1, 21)), "y": [2 * i + 1 for i in range(1, 21)]})
    result = replay_analysis(project, df)
    assert isinstance(result, AnalysisResult)
    assert result.method == "linear_regression"
    assert "x" in result.estimates
