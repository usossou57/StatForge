"""Tests T23.4 — calibration des poids pour enquêtes (via R survey)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from app.agent.tools import execute_tool
from app.errors import InvalidMethodInputError
from app.statistics.registry import get_method
from app.survey.calibration import (
    apply_calibrated_weights,
    run_calibration,
    run_poststratification,
    run_raking,
)
from app.survey.design import MISSING_WEIGHTS, SurveyDesign


def _make_survey_df(seed: int = 2025) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 240
    cluster_id = np.repeat(np.arange(1, 25), 10)
    strata = np.where(cluster_id <= 12, "A", "B")
    weights = rng.uniform(10.0, 20.0, size=n)
    cat1 = np.tile(["A", "B"], n // 2)
    cat2 = np.tile(["X", "X", "Y", "Y"], n // 4)
    return pd.DataFrame(
        {
            "w": weights,
            "strata": strata,
            "cluster": cluster_id,
            "cat1": cat1,
            "cat2": cat2,
            "x": rng.normal(10.0, 2.0, size=n),
            "z": rng.normal(0.0, 1.0, size=n),
        }
    )


@pytest.fixture
def survey_df() -> pd.DataFrame:
    return _make_survey_df()


@pytest.fixture
def design() -> SurveyDesign:
    return SurveyDesign(weight="w", strata="strata", cluster="cluster")


def _weighted_total(df: pd.DataFrame, variable: str, weights: pd.Series) -> float:
    return float((df[variable] * weights).sum())


def test_calibration_specs_registered() -> None:
    expected = {
        "survey_poststratification": "survey::postStratify",
        "survey_raking": "survey::rake",
        "survey_calibration": "survey::calibrate",
    }
    for method_id, r_reference in expected.items():
        spec, _ = get_method(method_id)
        assert spec.family == "survey"
        assert spec.engine == "r"
        assert spec.phase == 23
        assert spec.r_reference == r_reference


def test_poststratification_matches_stratum_targets(
    survey_df: pd.DataFrame, design: SurveyDesign
) -> None:
    population = {"A": 400.0, "B": 800.0}
    result = run_poststratification(survey_df, design, "cat1", population)
    assert result.method == "survey_poststratification"
    assert result.sample_size == len(survey_df)
    assert result.model_metrics["calibration_method"] == "poststratification"
    assert result.model_metrics["converged"] is True

    summary = result.model_metrics["tables"]["weights_summary"]
    assert [row["stage"] for row in summary] == [
        "initial",
        "calibrated",
        "change",
    ]
    assert summary[0]["sum"] == pytest.approx(float(survey_df["w"].sum()), rel=1e-9)
    assert summary[1]["sum"] == pytest.approx(1200.0, rel=1e-9)
    assert summary[1]["min"] > 0
    assert summary[2]["n_changed"] == len(survey_df)
    for row in summary:
        for value in row.values():
            assert not isinstance(value, (list, dict))
    assert "weights" not in result.model_metrics
    parsed = json.loads(result.to_json())
    assert parsed["model_metrics"]["tables"]["weights_summary"]

    calibrated = apply_calibrated_weights(survey_df, result)
    assert len(calibrated) == len(survey_df)
    assert "w_calibrated" in calibrated.columns
    assert "w_calibrated" not in survey_df.columns
    assert calibrated["w_calibrated"].sum() == pytest.approx(1200.0, rel=1e-9)
    for level, target in population.items():
        mask = calibrated["cat1"] == level
        assert calibrated.loc[mask, "w_calibrated"].sum() == pytest.approx(
            target, rel=1e-9
        )
        initial_total = survey_df.loc[mask, "w"].sum()
        expected_ratio = target / initial_total
        assert calibrated.loc[mask, "w_calibrated"].to_numpy() == pytest.approx(
            (survey_df.loc[mask, "w"] * expected_ratio).to_numpy(), rel=1e-9
        )

    direct = apply_calibrated_weights(
        survey_df,
        design,
        method="poststratification",
        strata="cat1",
        population=population,
    )
    assert direct["w_calibrated"].to_numpy() == pytest.approx(
        calibrated["w_calibrated"].to_numpy(), rel=1e-12
    )
    assert "run_poststratification" in result.generated_code
    assert "apply_calibrated_weights" in result.generated_code


def test_poststratification_multiple_strata(
    survey_df: pd.DataFrame, design: SurveyDesign
) -> None:
    population = pd.DataFrame(
        {
            "cat1": ["A", "A", "B", "B"],
            "cat2": ["X", "Y", "X", "Y"],
            "Freq": [100.0, 300.0, 200.0, 400.0],
        }
    )
    result = run_poststratification(
        survey_df, design, ["cat1", "cat2"], population
    )
    calibrated = apply_calibrated_weights(survey_df, result)
    for _, row in population.iterrows():
        mask = (calibrated["cat1"] == row["cat1"]) & (
            calibrated["cat2"] == row["cat2"]
        )
        assert calibrated.loc[mask, "w_calibrated"].sum() == pytest.approx(
            float(row["Freq"]), rel=1e-9
        )
    assert result.variables["cat1"]["role"] == "calibration_strata"
    assert result.variables["cat2"]["role"] == "calibration_strata"


def test_poststratification_partial_and_missing_strata(
    survey_df: pd.DataFrame, design: SurveyDesign
) -> None:
    population = {"A": 400.0, "B": 800.0, "C": 100.0}
    with pytest.raises(InvalidMethodInputError, match="absentes de l'échantillon"):
        run_poststratification(survey_df, design, "cat1", population)

    result = run_poststratification(
        survey_df, design, "cat1", population, partial=True
    )
    assert result.warnings
    assert any("absent" in w.lower() for w in result.warnings)
    calibrated = apply_calibrated_weights(survey_df, result)
    assert calibrated["w_calibrated"].sum() == pytest.approx(1200.0, rel=1e-9)

    with pytest.raises(InvalidMethodInputError, match="absentes de la population"):
        run_poststratification(
            survey_df, design, "cat1", {"A": 400.0}
        )


def test_poststratification_missing_values_and_apply_alignment(
    survey_df: pd.DataFrame, design: SurveyDesign
) -> None:
    df = survey_df.copy()
    df.loc[0, "w"] = float("nan")
    df.loc[1, "cat1"] = float("nan")
    result = run_poststratification(
        df, design, "cat1", {"A": 400.0, "B": 800.0}
    )
    assert result.sample_size == len(df) - 2
    assert any("Suppression de 2" in line for line in result.preprocessing)
    assert MISSING_WEIGHTS in [d.code for d in result.diagnostics]

    calibrated = apply_calibrated_weights(df, result)
    assert len(calibrated) == len(df)
    assert pd.isna(calibrated.loc[0, "w_calibrated"])
    assert pd.isna(calibrated.loc[1, "w_calibrated"])
    assert calibrated["w_calibrated"].notna().sum() == len(df) - 2


def test_poststratification_validation_errors(
    survey_df: pd.DataFrame, design: SurveyDesign
) -> None:
    with pytest.raises(InvalidMethodInputError, match="absente"):
        run_poststratification(
            survey_df, design, "inconnue", {"A": 1.0}
        )
    with pytest.raises(InvalidMethodInputError, match="strictement positifs"):
        run_poststratification(
            survey_df, design, "cat1", {"A": 0.0, "B": 800.0}
        )
    with pytest.raises(InvalidMethodInputError, match="booléen"):
        run_poststratification(
            survey_df, design, "cat1", {"A": 400.0, "B": 800.0}, partial="oui"  # type: ignore[arg-type]
        )
    duplicate = pd.DataFrame(
        {"cat1": ["A", "A"], "Freq": [100.0, 200.0]}
    )
    with pytest.raises(InvalidMethodInputError, match="double"):
        run_poststratification(survey_df, design, "cat1", duplicate)
    with pytest.raises(InvalidMethodInputError, match="plusieurs"):
        run_poststratification(
            survey_df, design, ["cat1", "cat2"], {"A": 100.0}
        )
    df = survey_df.copy()
    df.loc[0, "w"] = 0.0
    with pytest.raises(InvalidMethodInputError, match="poids"):
        run_poststratification(df, design, "cat1", {"A": 400.0, "B": 800.0})


def test_raking_converges_to_margins(
    survey_df: pd.DataFrame, design: SurveyDesign
) -> None:
    margins = {
        "cat1": {"A": 400.0, "B": 800.0},
        "cat2": {"X": 600.0, "Y": 600.0},
    }
    result = run_raking(
        survey_df, design, margins, max_iterations=50, epsilon=1e-8
    )
    assert result.method == "survey_raking"
    assert result.model_metrics["calibration_method"] == "raking"
    assert result.model_metrics["converged"] is True
    assert "NONCONVERGENCE" not in [d.code for d in result.diagnostics]
    summary = result.model_metrics["tables"]["weights_summary"]
    assert summary[1]["sum"] == pytest.approx(1200.0, rel=1e-8)
    assert summary[1]["min"] > 0

    calibrated = apply_calibrated_weights(survey_df, result)
    for variable, targets in margins.items():
        for level, target in targets.items():
            mask = calibrated[variable] == level
            assert calibrated.loc[mask, "w_calibrated"].sum() == pytest.approx(
                target, rel=1e-6
            )
    assert "run_raking" in result.generated_code


def test_raking_nonconvergence_diagnostic(
    survey_df: pd.DataFrame, design: SurveyDesign
) -> None:
    margins = {
        "cat1": {"A": 10.0, "B": 20.0},
        "cat2": {"X": 15.0, "Y": 15.0},
    }
    result = run_raking(
        survey_df, design, margins, max_iterations=1, epsilon=1e-9
    )
    assert result.model_metrics["converged"] is False
    assert "NONCONVERGENCE" in [d.code for d in result.diagnostics]
    assert result.warnings
    calibrated = apply_calibrated_weights(survey_df, result)
    assert calibrated["w_calibrated"].notna().all()


def test_raking_validation_errors(
    survey_df: pd.DataFrame, design: SurveyDesign
) -> None:
    with pytest.raises(InvalidMethodInputError, match="non vide"):
        run_raking(survey_df, design, {})
    with pytest.raises(InvalidMethodInputError, match="égaux"):
        run_raking(
            survey_df,
            design,
            {
                "cat1": {"A": 400.0, "B": 800.0},
                "cat2": {"X": 500.0, "Y": 600.0},
            },
        )
    with pytest.raises(InvalidMethodInputError, match="échantillon"):
        run_raking(
            survey_df,
            design,
            {"cat1": {"A": 400.0, "B": 800.0, "C": 100.0}},
        )
    with pytest.raises(InvalidMethodInputError, match="marges"):
        run_raking(
            survey_df,
            design,
            {"cat1": {"A": 400.0, "C": 800.0}},
        )
    with pytest.raises(InvalidMethodInputError, match="max_iterations"):
        run_raking(
            survey_df,
            design,
            {"cat1": {"A": 400.0, "B": 800.0}},
            max_iterations=0,
        )
    with pytest.raises(InvalidMethodInputError, match="epsilon"):
        run_raking(
            survey_df,
            design,
            {"cat1": {"A": 400.0, "B": 800.0}},
            epsilon=0.0,
        )


def test_calibration_linear_matches_target_totals(
    survey_df: pd.DataFrame, design: SurveyDesign
) -> None:
    initial_total = float(survey_df["w"].sum())
    target_x = _weighted_total(survey_df, "x", survey_df["w"]) * 1.05
    target_z = _weighted_total(survey_df, "z", survey_df["w"]) + 5.0
    result = run_calibration(
        survey_df,
        design,
        ["x", "z"],
        {"x": target_x, "z": target_z},
        method="linear",
        population_size=initial_total,
    )
    assert result.method == "survey_calibration"
    assert result.model_metrics["calibration_method"] == "calibration"
    assert result.model_metrics["converged"] is True
    assert result.variables["x"]["role"] == "calibration_variable"
    summary = result.model_metrics["tables"]["weights_summary"]
    assert summary[1]["sum"] == pytest.approx(initial_total, rel=1e-9)

    calibrated = apply_calibrated_weights(survey_df, result)
    weights = calibrated["w_calibrated"]
    assert weights.sum() == pytest.approx(initial_total, rel=1e-9)
    assert _weighted_total(calibrated, "x", weights) == pytest.approx(
        target_x, rel=1e-6
    )
    assert _weighted_total(calibrated, "z", weights) == pytest.approx(
        target_z, rel=1e-6
    )
    assert "run_calibration" in result.generated_code


@pytest.mark.parametrize("method", ["raking", "logit"])
def test_calibration_raking_and_logit(
    survey_df: pd.DataFrame, design: SurveyDesign, method: str
) -> None:
    target_x = _weighted_total(survey_df, "x", survey_df["w"]) * 1.02
    result = run_calibration(
        survey_df,
        design,
        "x",
        {"x": target_x},
        method=method,
    )
    assert result.model_metrics["converged"] is True
    calibrated = apply_calibrated_weights(survey_df, result)
    weights = calibrated["w_calibrated"]
    assert weights.min() > 0
    assert weights.sum() == pytest.approx(float(survey_df["w"].sum()), rel=1e-6)
    assert _weighted_total(calibrated, "x", weights) == pytest.approx(
        target_x, rel=1e-5
    )


def test_calibration_validation_errors(
    survey_df: pd.DataFrame, design: SurveyDesign
) -> None:
    target_x = float((survey_df["x"] * survey_df["w"]).sum())
    with pytest.raises(InvalidMethodInputError, match="non supportée"):
        run_calibration(
            survey_df, design, "x", {"x": target_x}, method="inexistante"
        )
    with pytest.raises(InvalidMethodInputError, match="exactement"):
        run_calibration(
            survey_df, design, "x", {"x": target_x, "z": 0.0}
        )
    with pytest.raises(InvalidMethodInputError, match="numérique"):
        run_calibration(
            survey_df, design, "cat1", {"cat1": 10.0}
        )
    with pytest.raises(InvalidMethodInputError, match="bornes"):
        run_calibration(
            survey_df,
            design,
            "x",
            {"x": target_x},
            method="logit",
            bounds=(2.0, 0.5),
        )
    with pytest.raises(InvalidMethodInputError, match="population_size"):
        run_calibration(
            survey_df,
            design,
            "x",
            {"x": target_x},
            population_size=0.0,
        )
    with pytest.raises(InvalidMethodInputError, match="max_iterations"):
        run_calibration(
            survey_df, design, "x", {"x": target_x}, max_iterations=0
        )
    with pytest.raises(InvalidMethodInputError, match="epsilon"):
        run_calibration(
            survey_df, design, "x", {"x": target_x}, epsilon=0.0
        )


def test_apply_calibrated_weights_validation(
    survey_df: pd.DataFrame, design: SurveyDesign
) -> None:
    with pytest.raises(InvalidMethodInputError, match="method"):
        apply_calibrated_weights(survey_df, design)
    with pytest.raises(InvalidMethodInputError, match="inconnue"):
        apply_calibrated_weights(survey_df, design, method="inconnue")
    with pytest.raises(InvalidMethodInputError, match="spécification"):
        result = run_poststratification(
            survey_df, design, "cat1", {"A": 400.0, "B": 800.0}
        )
        result.model_metrics.pop("calibration_spec")
        apply_calibrated_weights(survey_df, result)


def test_execute_tool_calibration_functions(
    survey_df: pd.DataFrame,
) -> None:
    post = execute_tool(
        name="run_poststratification",
        arguments={
            "strata_variables": "cat1",
            "population": {"A": 400.0, "B": 800.0},
            "weight": "w",
            "strata": "strata",
            "cluster": "cluster",
        },
        df=survey_df,
    )
    assert post.method == "survey_poststratification"

    rake = execute_tool(
        name="run_raking",
        arguments={
            "margins": {
                "cat1": {"A": 400.0, "B": 800.0},
                "cat2": {"X": 600.0, "Y": 600.0},
            },
            "epsilon": 1e-8,
            "weight": "w",
            "strata": "strata",
            "cluster": "cluster",
        },
        df=survey_df,
    )
    assert rake.method == "survey_raking"

    target_x = float((survey_df["x"] * survey_df["w"]).sum()) * 1.02
    calibration = execute_tool(
        name="run_calibration",
        arguments={
            "variables": "x",
            "population_totals": {"x": target_x},
            "method": "linear",
            "weight": "w",
            "strata": "strata",
            "cluster": "cluster",
        },
        df=survey_df,
    )
    assert calibration.method == "survey_calibration"
