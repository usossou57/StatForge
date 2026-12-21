"""Tests T23.1 — SurveyDesign et validation du plan de sondage."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pandas as pd
import pytest

from app.errors import InvalidMethodInputError
from app.survey.design import (
    MISSING_WEIGHTS,
    NONPOSITIVE_WEIGHTS,
    SINGLE_PSU_STRATUM,
    SurveyDesign,
    validate_survey_design,
)


def _valid_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "w": [1.0, 2.0, 1.5, 2.5, 1.0, 3.0],
            "strata": ["A", "A", "A", "A", "B", "B"],
            "cluster": [1, 1, 2, 2, 3, 4],
            "y": [10.0, 12.0, 11.0, 13.0, 9.0, 8.0],
        }
    )


def test_survey_design_matches_v2_section_7_3() -> None:
    design = SurveyDesign()
    assert design.weight is None
    assert design.strata is None
    assert design.cluster is None
    assert design.fpc is None
    assert design.nest is False
    assert design.domain is None

    custom = SurveyDesign(
        weight="w",
        strata="strata",
        cluster="cluster",
        fpc="fpc",
        nest=True,
        domain="region",
    )
    assert custom.weight == "w"
    assert custom.strata == "strata"
    assert custom.cluster == "cluster"
    assert custom.fpc == "fpc"
    assert custom.nest is True
    assert custom.domain == "region"


def test_survey_design_is_frozen() -> None:
    design = SurveyDesign(weight="w")
    with pytest.raises(FrozenInstanceError):
        design.weight = "autre"  # type: ignore[misc]


def test_validate_valid_design_returns_no_findings() -> None:
    df = _valid_df()
    design = SurveyDesign(weight="w", strata="strata", cluster="cluster", domain="strata")
    assert validate_survey_design(df, design) == []


def test_validate_without_weight_skips_weight_checks() -> None:
    df = pd.DataFrame({"strata": ["A", "A"], "cluster": [1, 2]})
    design = SurveyDesign(strata="strata", cluster="cluster")
    assert validate_survey_design(df, design) == []


def test_validate_detects_missing_weights() -> None:
    df = _valid_df()
    df.loc[1, "w"] = float("nan")
    findings = validate_survey_design(df, SurveyDesign(weight="w"))
    codes = [f.code for f in findings]
    assert MISSING_WEIGHTS in codes
    finding = next(f for f in findings if f.code == MISSING_WEIGHTS)
    assert finding.details["column"] == "w"
    assert finding.details["n_missing"] == 1


def test_validate_detects_nonpositive_weights() -> None:
    df = _valid_df()
    df.loc[2, "w"] = 0.0
    df.loc[4, "w"] = -1.5
    findings = validate_survey_design(df, SurveyDesign(weight="w"))
    finding = next(f for f in findings if f.code == NONPOSITIVE_WEIGHTS)
    assert finding.details["column"] == "w"
    assert finding.details["n_nonpositive"] == 2
    assert finding.details["min_value"] == -1.5
    assert finding.details["row_positions"] == [2, 4]


def test_validate_missing_weights_not_counted_as_nonpositive() -> None:
    df = _valid_df()
    df.loc[0, "w"] = float("nan")
    findings = validate_survey_design(df, SurveyDesign(weight="w"))
    codes = [f.code for f in findings]
    assert MISSING_WEIGHTS in codes
    assert NONPOSITIVE_WEIGHTS not in codes


def test_validate_detects_single_psu_stratum_with_cluster() -> None:
    df = pd.DataFrame(
        {
            "w": [1.0, 1.0, 1.0, 1.0],
            "strata": ["A", "A", "B", "B"],
            "cluster": [1, 1, 2, 3],
        }
    )
    design = SurveyDesign(weight="w", strata="strata", cluster="cluster")
    findings = validate_survey_design(df, design)
    finding = next(f for f in findings if f.code == SINGLE_PSU_STRATUM)
    assert finding.details["strata_column"] == "strata"
    assert finding.details["cluster_column"] == "cluster"
    assert finding.details["strata"] == ["A"]
    assert finding.details["n_strata_affected"] == 1


def test_validate_single_psu_stratum_without_cluster_counts_rows() -> None:
    df = pd.DataFrame({"strata": ["A", "A", "B"], "y": [1.0, 2.0, 3.0]})
    findings = validate_survey_design(df, SurveyDesign(strata="strata"))
    finding = next(f for f in findings if f.code == SINGLE_PSU_STRATUM)
    assert finding.details["cluster_column"] is None
    assert finding.details["strata"] == ["B"]


def test_validate_multiple_findings_can_coexist() -> None:
    df = pd.DataFrame(
        {
            "w": [0.0, float("nan"), 2.0, 2.0],
            "strata": ["A", "A", "B", "B"],
            "cluster": [1, 1, 2, 3],
        }
    )
    design = SurveyDesign(weight="w", strata="strata", cluster="cluster")
    codes = {f.code for f in validate_survey_design(df, design)}
    assert codes == {NONPOSITIVE_WEIGHTS, MISSING_WEIGHTS, SINGLE_PSU_STRATUM}


def test_validate_rejects_missing_columns() -> None:
    df = _valid_df()
    with pytest.raises(InvalidMethodInputError, match="absentes"):
        validate_survey_design(df, SurveyDesign(weight="inconnue"))


def test_validate_rejects_non_numeric_weight_column() -> None:
    df = _valid_df()
    df["w"] = ["a", "b", "c", "d", "e", "f"]
    with pytest.raises(InvalidMethodInputError, match="numérique"):
        validate_survey_design(df, SurveyDesign(weight="w"))


def test_validate_rejects_bad_arguments() -> None:
    df = _valid_df()
    with pytest.raises(InvalidMethodInputError, match="DataFrame"):
        validate_survey_design("pas un df", SurveyDesign())  # type: ignore[arg-type]
    with pytest.raises(InvalidMethodInputError, match="SurveyDesign"):
        validate_survey_design(df, {"weight": "w"})  # type: ignore[arg-type]
