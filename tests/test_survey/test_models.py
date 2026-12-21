"""Tests T23.3 — modèles pour enquêtes (survey::svyglm via R)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf

from app.agent.tools import execute_tool
from app.errors import InvalidMethodInputError
from app.statistics.registry import get_method
from app.survey.design import SurveyDesign
from app.survey.models import run_survey_glm


def _reference_params(reference: object) -> dict[str, float]:
    out: dict[str, float] = {}
    for name, value in reference.params.items():  # type: ignore[attr-defined]
        if name == "Intercept":
            key = "(Intercept)"
        elif name.startswith("C(cat)[T."):
            key = "cat" + name[len("C(cat)[T."):-1]
        else:
            key = name
        out[key] = float(value)
    return out


def _make_glm_df(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 240
    cluster_id = np.repeat(np.arange(1, 25), 10)
    strata = np.where(cluster_id <= 12, "A", "B")
    weights = rng.uniform(10.0, 20.0, size=n)
    x = rng.normal(0.0, 1.0, size=n)
    cat = rng.choice(["A", "B", "C"], size=n)
    cat_effect = pd.Series(cat).map({"A": 0.0, "B": 1.0, "C": -1.0}).to_numpy()
    y = 2.0 + 1.5 * x + cat_effect + rng.normal(0.0, 1.0, size=n)
    prob = 1.0 / (1.0 + np.exp(-(0.2 + 0.8 * x)))
    binary = rng.binomial(1, prob)
    count = rng.poisson(np.exp(0.5 + 0.3 * x))
    return pd.DataFrame(
        {
            "w": weights,
            "strata": strata,
            "cluster": cluster_id,
            "x": x,
            "cat": cat,
            "y": y,
            "bin": binary,
            "count": count,
        }
    )


@pytest.fixture
def glm_df() -> pd.DataFrame:
    return _make_glm_df()


@pytest.fixture
def design() -> SurveyDesign:
    return SurveyDesign(weight="w", strata="strata", cluster="cluster")


def test_survey_glm_spec_registered() -> None:
    spec, _ = get_method("survey_glm")
    assert spec.family == "survey"
    assert spec.engine == "r"
    assert spec.phase == 23
    assert spec.r_reference == "survey::svyglm"


def test_survey_glm_gaussian_matches_weighted_least_squares(
    glm_df: pd.DataFrame, design: SurveyDesign
) -> None:
    result = run_survey_glm(glm_df, design, "y", ["x", "cat"], family="gaussian")
    assert result.method == "survey_glm"
    assert result.model_metrics["family"] == "gaussian"
    assert result.model_metrics["converged"] is True
    assert result.model_metrics["n_obs_used"] == len(glm_df)

    reference = smf.wls(
        "y ~ x + C(cat)", data=glm_df, weights=glm_df["w"]
    ).fit()
    for name, value in _reference_params(reference).items():
        assert result.estimates[name] == pytest.approx(value, rel=1e-6)
    for name in result.estimates:
        assert result.standard_errors[name] > 0
        assert name in result.p_values
        lower, upper = result.confidence_intervals[name]
        assert lower < result.estimates[name] < upper
    assert result.model_metrics["deviance"] is not None
    assert result.model_metrics["null_deviance"] is not None
    assert result.model_metrics["df_residual"] is not None
    assert result.model_metrics["aic"] is not None
    assert "run_survey_glm" in result.generated_code


def test_survey_glm_binomial(
    glm_df: pd.DataFrame, design: SurveyDesign
) -> None:
    result = run_survey_glm(
        glm_df, design, "bin", ["x"], family="binomial"
    )
    assert result.model_metrics["family"] == "binomial"
    assert result.model_metrics["converged"] is True
    assert result.estimates["x"] > 0
    reference = smf.glm(
        "bin ~ x",
        data=glm_df,
        family=sm.families.Binomial(),
        freq_weights=glm_df["w"],
    ).fit()
    for name, value in _reference_params(reference).items():
        assert result.estimates[name] == pytest.approx(value, rel=1e-4)


def test_survey_glm_quasibinomial_and_poisson(
    glm_df: pd.DataFrame, design: SurveyDesign
) -> None:
    quasi = run_survey_glm(
        glm_df, design, "bin", ["x", "cat"], family="quasibinomial"
    )
    assert quasi.model_metrics["family"] == "quasibinomial"
    assert quasi.model_metrics["dispersion"] is not None

    poisson = run_survey_glm(
        glm_df, design, "count", ["x"], family="poisson"
    )
    assert poisson.model_metrics["family"] == "poisson"
    assert poisson.estimates["x"] > 0
    reference = smf.glm(
        "count ~ x",
        data=glm_df,
        family=sm.families.Poisson(),
        freq_weights=glm_df["w"],
    ).fit()
    for name, value in _reference_params(reference).items():
        assert poisson.estimates[name] == pytest.approx(value, rel=1e-4)


def test_survey_glm_bool_outcome_is_converted(
    glm_df: pd.DataFrame, design: SurveyDesign
) -> None:
    df = glm_df.copy()
    df["flag"] = df["bin"].astype(bool)
    result = run_survey_glm(df, design, "flag", ["x"], family="binomial")
    assert result.model_metrics["family"] == "binomial"
    assert result.model_metrics["converged"] is True


def test_survey_glm_missing_values_dropped(
    glm_df: pd.DataFrame, design: SurveyDesign
) -> None:
    df = glm_df.copy()
    df.loc[0, "y"] = float("nan")
    df.loc[1, "x"] = float("nan")
    result = run_survey_glm(df, design, "y", ["x"], family="gaussian")
    assert result.sample_size == len(df) - 2
    assert any("Suppression de 2" in line for line in result.preprocessing)


def test_survey_glm_validation_errors(
    glm_df: pd.DataFrame, design: SurveyDesign
) -> None:
    with pytest.raises(InvalidMethodInputError, match="Famille"):
        run_survey_glm(glm_df, design, "y", ["x"], family="inexistante")
    with pytest.raises(InvalidMethodInputError, match="predictors"):
        run_survey_glm(glm_df, design, "y", [], family="gaussian")
    with pytest.raises(InvalidMethodInputError, match="absente"):
        run_survey_glm(glm_df, design, "y", ["inconnue"], family="gaussian")
    with pytest.raises(InvalidMethodInputError, match="numérique"):
        run_survey_glm(glm_df, design, "cat", ["x"], family="gaussian")
    with pytest.raises(InvalidMethodInputError, match="binaire"):
        run_survey_glm(glm_df, design, "y", ["x"], family="binomial")
    df = glm_df.copy()
    df.loc[0, "w"] = 0.0
    with pytest.raises(InvalidMethodInputError, match="poids"):
        run_survey_glm(df, design, "y", ["x"], family="gaussian")
    with pytest.raises(InvalidMethodInputError, match="DataFrame"):
        run_survey_glm("pas un df", design, "y", ["x"])  # type: ignore[arg-type]
    with pytest.raises(InvalidMethodInputError, match="SurveyDesign"):
        run_survey_glm(glm_df, {"weight": "w"}, "y", ["x"])  # type: ignore[arg-type]
    with pytest.raises(InvalidMethodInputError, match="Observations"):
        run_survey_glm(glm_df.iloc[:5], design, "y", ["x"], family="gaussian")


def test_execute_tool_survey_glm(glm_df: pd.DataFrame) -> None:
    result = execute_tool(
        name="run_survey_glm",
        arguments={
            "outcome": "y",
            "predictors": ["x", "cat"],
            "family": "gaussian",
            "weight": "w",
            "strata": "strata",
            "cluster": "cluster",
        },
        df=glm_df,
    )
    assert result.method == "survey_glm"
    assert "x" in result.estimates
