"""Tests T23.2 — estimations pondérées pour enquêtes (via R survey)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.agent.tools import execute_tool
from app.errors import InvalidMethodInputError
from app.statistics.registry import get_method
from app.survey.design import MISSING_WEIGHTS, SurveyDesign
from app.survey.estimates import (
    run_survey_crosstab,
    run_survey_mean,
    run_survey_proportion,
    run_survey_total,
)


def _make_survey_df(*, high_deff: bool = False, seed: int = 2024) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 240
    cluster_id = np.repeat(np.arange(1, 25), 10)
    strata = np.where(cluster_id <= 12, "A", "B")
    weights = rng.uniform(10.0, 20.0, size=n)
    domain = np.tile(np.repeat(["D1", "D2"], 2), n // 4)
    row = np.tile(["R1", "R2"], n // 2)
    col = np.repeat(["C1", "C2"], n // 2)
    if high_deff:
        y = cluster_id * 5.0 + rng.normal(0.0, 0.1, size=n)
    else:
        y = rng.normal(10.0, 2.0, size=n)
    binary = rng.binomial(1, 0.4, size=n)
    category = np.where(rng.random(n) < 0.5, "oui", "non")
    flag = rng.random(n) < 0.3
    return pd.DataFrame(
        {
            "w": weights,
            "strata": strata,
            "cluster": cluster_id,
            "y": y,
            "bin": binary,
            "cat": category,
            "flag": flag,
            "dom": domain,
            "row": row,
            "col": col,
        }
    )


@pytest.fixture
def survey_df() -> pd.DataFrame:
    return _make_survey_df()


@pytest.fixture
def design() -> SurveyDesign:
    return SurveyDesign(weight="w", strata="strata", cluster="cluster")


def _weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    return float((values * weights).sum() / weights.sum())


def test_specs_registered_as_r_survey_methods() -> None:
    for method_id in (
        "survey_mean",
        "survey_total",
        "survey_proportion",
        "survey_crosstab",
    ):
        spec, _ = get_method(method_id)
        assert spec.family == "survey"
        assert spec.engine == "r"
        assert spec.phase == 23


def test_survey_mean_matches_weighted_formula(
    survey_df: pd.DataFrame, design: SurveyDesign
) -> None:
    result = run_survey_mean(survey_df, design, "y")
    expected = _weighted_mean(survey_df["y"], survey_df["w"])
    assert result.method == "survey_mean"
    assert result.estimates["y"] == pytest.approx(expected, rel=1e-7)
    assert result.standard_errors["y"] > 0
    lower, upper = result.confidence_intervals["y"]
    assert lower < result.estimates["y"] < upper
    assert result.sample_size == len(survey_df)
    assert result.model_metrics["statistic"] == "mean"
    assert "y" in result.model_metrics["deff"]
    assert result.model_metrics["deff"]["y"] is not None
    assert result.model_metrics["tables"]["estimates"]
    assert "HIGH_DESIGN_EFFECT" not in [d.code for d in result.diagnostics]
    assert "run_survey_mean" in result.generated_code


def test_survey_mean_domain_uses_svyby(
    survey_df: pd.DataFrame, design: SurveyDesign
) -> None:
    result = run_survey_mean(survey_df, design, "y", domain="dom")
    assert set(result.estimates) == {"dom=D1", "dom=D2"}
    for level in ("D1", "D2"):
        subset = survey_df[survey_df["dom"] == level]
        expected = _weighted_mean(subset["y"], subset["w"])
        assert result.estimates[f"dom={level}"] == pytest.approx(
            expected, rel=1e-7
        )
    assert result.variables["dom"]["role"] == "domain"
    rows = result.model_metrics["tables"]["estimates"]
    assert {row["domain"] for row in rows} == {"D1", "D2"}


def test_survey_mean_uses_design_domain_when_domain_not_passed(
    survey_df: pd.DataFrame,
) -> None:
    design = SurveyDesign(
        weight="w", strata="strata", cluster="cluster", domain="dom"
    )
    result = run_survey_mean(survey_df, design, "y")
    assert set(result.estimates) == {"dom=D1", "dom=D2"}


def test_survey_total_matches_weighted_sum(
    survey_df: pd.DataFrame, design: SurveyDesign
) -> None:
    result = run_survey_total(survey_df, design, "y")
    expected = float((survey_df["y"] * survey_df["w"]).sum())
    assert result.estimates["y"] == pytest.approx(expected, rel=1e-7)
    assert result.standard_errors["y"] > 0

    by_domain = run_survey_total(survey_df, design, "y", domain="dom")
    for level in ("D1", "D2"):
        subset = survey_df[survey_df["dom"] == level]
        expected_domain = float((subset["y"] * subset["w"]).sum())
        assert by_domain.estimates[f"dom={level}"] == pytest.approx(
            expected_domain, rel=1e-7
        )


def test_survey_proportion_binary_and_categorical(
    survey_df: pd.DataFrame, design: SurveyDesign
) -> None:
    result = run_survey_proportion(survey_df, design, "bin")
    expected = _weighted_mean(survey_df["bin"], survey_df["w"])
    assert result.estimates["bin=1"] == pytest.approx(expected, rel=1e-7)
    assert result.model_metrics["level"] == "1"

    cat_result = run_survey_proportion(survey_df, design, "cat", level="oui")
    indicator = (survey_df["cat"] == "oui").astype(float)
    expected_cat = _weighted_mean(indicator, survey_df["w"])
    assert cat_result.estimates["cat=oui"] == pytest.approx(expected_cat, rel=1e-7)

    bool_result = run_survey_proportion(survey_df, design, "flag")
    expected_bool = _weighted_mean(survey_df["flag"].astype(float), survey_df["w"])
    assert bool_result.estimates["flag=True"] == pytest.approx(
        expected_bool, rel=1e-7
    )


def test_survey_proportion_domain(
    survey_df: pd.DataFrame, design: SurveyDesign
) -> None:
    result = run_survey_proportion(survey_df, design, "bin", domain="dom")
    assert set(result.estimates) == {"dom=D1|bin=1", "dom=D2|bin=1"}
    for level in ("D1", "D2"):
        subset = survey_df[survey_df["dom"] == level]
        expected = _weighted_mean(subset["bin"], subset["w"])
        assert result.estimates[f"dom={level}|bin=1"] == pytest.approx(
            expected, rel=1e-7
        )


def test_survey_proportion_level_validation(
    survey_df: pd.DataFrame, design: SurveyDesign
) -> None:
    with pytest.raises(InvalidMethodInputError, match="level"):
        run_survey_proportion(survey_df, design, "cat")
    with pytest.raises(InvalidMethodInputError, match="absent"):
        run_survey_proportion(survey_df, design, "cat", level="inconnu")
    with pytest.raises(InvalidMethodInputError, match="non binaire"):
        run_survey_proportion(survey_df, design, "y")


def test_survey_crosstab_matches_weighted_cell_proportions(
    survey_df: pd.DataFrame, design: SurveyDesign
) -> None:
    result = run_survey_crosstab(survey_df, design, "row", "col")
    assert len(result.estimates) == 4
    assert sum(result.estimates.values()) == pytest.approx(1.0, rel=1e-7)
    total_w = survey_df["w"].sum()
    for r in ("R1", "R2"):
        for c in ("C1", "C2"):
            key = f"row={r}|col={c}"
            mask = (survey_df["row"] == r) & (survey_df["col"] == c)
            expected = float(survey_df.loc[mask, "w"].sum() / total_w)
            assert result.estimates[key] == pytest.approx(expected, rel=1e-7)


def test_survey_crosstab_with_domain(
    survey_df: pd.DataFrame, design: SurveyDesign
) -> None:
    result = run_survey_crosstab(survey_df, design, "row", "col", domain="dom")
    assert len(result.estimates) == 8
    for level in ("D1", "D2"):
        keys = [k for k in result.estimates if k.startswith(f"dom={level}|")]
        assert len(keys) == 4
        assert sum(result.estimates[k] for k in keys) == pytest.approx(1.0, rel=1e-7)


def test_high_design_effect_diagnostic() -> None:
    df = _make_survey_df(high_deff=True)
    design = SurveyDesign(weight="w", strata="strata", cluster="cluster")
    result = run_survey_mean(df, design, "y")
    assert result.model_metrics["max_deff"] is not None
    assert result.model_metrics["max_deff"] > 2.0
    finding = next(d for d in result.diagnostics if d.code == "HIGH_DESIGN_EFFECT")
    assert finding.details["threshold"] == 2.0
    assert "source" in finding.details
    assert finding.details["deff"]


def test_missing_values_are_dropped_and_logged(
    survey_df: pd.DataFrame, design: SurveyDesign
) -> None:
    df = survey_df.copy()
    df.loc[0, "y"] = float("nan")
    df.loc[1, "w"] = float("nan")
    result = run_survey_mean(df, design, "y")
    assert result.sample_size == len(df) - 2
    assert result.model_metrics["n_obs_used"] == len(df) - 2
    assert any("Suppression de 2" in line for line in result.preprocessing)
    assert MISSING_WEIGHTS in [d.code for d in result.diagnostics]


def test_nonpositive_weights_raise(
    survey_df: pd.DataFrame, design: SurveyDesign
) -> None:
    df = survey_df.copy()
    df.loc[0, "w"] = 0.0
    with pytest.raises(InvalidMethodInputError, match="poids"):
        run_survey_mean(df, design, "y")


def test_invalid_inputs(survey_df: pd.DataFrame, design: SurveyDesign) -> None:
    with pytest.raises(InvalidMethodInputError, match="absente"):
        run_survey_mean(survey_df, design, "inconnue")
    with pytest.raises(InvalidMethodInputError, match="numérique"):
        run_survey_mean(survey_df, design, "cat")
    with pytest.raises(InvalidMethodInputError, match="DataFrame"):
        run_survey_mean("pas un df", design, "y")  # type: ignore[arg-type]
    with pytest.raises(InvalidMethodInputError, match="SurveyDesign"):
        run_survey_mean(survey_df, {"weight": "w"}, "y")  # type: ignore[arg-type]
    with pytest.raises(InvalidMethodInputError, match="observations"):
        run_survey_mean(survey_df.iloc[:1], design, "y")


def test_execute_tool_survey_mean(
    survey_df: pd.DataFrame,
) -> None:
    result = execute_tool(
        name="run_survey_mean",
        arguments={
            "variable": "y",
            "weight": "w",
            "strata": "strata",
            "cluster": "cluster",
            "domain": "dom",
        },
        df=survey_df,
    )
    assert result.method == "survey_mean"
    assert set(result.estimates) == {"dom=D1", "dom=D2"}
