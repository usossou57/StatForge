"""Tests T23.5 — méthodes de variance pour enquêtes (Taylor, bootstrap, jackknife)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.agent.tools import execute_tool
from app.errors import InvalidMethodInputError
from app.survey.design import SurveyDesign
from app.survey.estimates import (
    run_survey_crosstab,
    run_survey_mean,
    run_survey_proportion,
    run_survey_total,
)
from app.survey.variance import (
    DEFAULT_BOOTSTRAP_REPLICATES,
    build_variance_spec,
    normalize_replicates,
    normalize_variance_method,
)


def _make_survey_df(seed: int = 2025) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 240
    cluster_id = np.repeat(np.arange(1, 25), 10)
    strata = np.where(cluster_id <= 12, "A", "B")
    weights = rng.uniform(10.0, 20.0, size=n)
    domain = np.tile(np.repeat(["D1", "D2"], 2), n // 4)
    row = np.tile(["R1", "R2"], n // 2)
    col = np.repeat(["C1", "C2"], n // 2)
    return pd.DataFrame(
        {
            "w": weights,
            "strata": strata,
            "cluster": cluster_id,
            "y": rng.normal(10.0, 2.0, size=n),
            "bin": rng.binomial(1, 0.4, size=n),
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


def test_normalize_variance_method() -> None:
    assert normalize_variance_method("taylor") == "taylor"
    assert normalize_variance_method("Taylor") == "taylor"
    assert normalize_variance_method("linearization") == "taylor"
    assert normalize_variance_method("bootstrap") == "bootstrap"
    assert normalize_variance_method("jackknife") == "jackknife"
    assert normalize_variance_method("jk") == "jackknife"
    with pytest.raises(InvalidMethodInputError, match="non supportée"):
        normalize_variance_method("bayesian")
    with pytest.raises(InvalidMethodInputError, match="chaîne non vide"):
        normalize_variance_method("")


def test_normalize_replicates() -> None:
    assert normalize_replicates(None, variance_method="taylor") is None
    assert normalize_replicates(None, variance_method="bootstrap") == DEFAULT_BOOTSTRAP_REPLICATES
    assert normalize_replicates(80, variance_method="bootstrap") == 80
    assert normalize_replicates(None, variance_method="jackknife") is None
    assert normalize_replicates(50, variance_method="jackknife") == 50
    with pytest.raises(InvalidMethodInputError, match="ne s'applique"):
        normalize_replicates(10, variance_method="taylor")
    with pytest.raises(InvalidMethodInputError, match=">= 2"):
        normalize_replicates(1, variance_method="bootstrap")
    with pytest.raises(InvalidMethodInputError, match="entier"):
        normalize_replicates(10.5, variance_method="bootstrap")  # type: ignore[arg-type]


def test_build_variance_spec() -> None:
    assert build_variance_spec() == {"method": "taylor"}
    assert build_variance_spec("bootstrap", 120) == {"method": "bootstrap", "replicates": 120}
    assert build_variance_spec("jackknife") == {"method": "jackknife"}


def test_default_taylor_unchanged(survey_df: pd.DataFrame, design: SurveyDesign) -> None:
    result = run_survey_mean(survey_df, design, "y")
    assert result.model_metrics["variance_method"] == "taylor"
    assert result.model_metrics["variance"] == {"method": "taylor"}
    assert "variance=taylor" in " ".join(result.execution_log)


def test_bootstrap_mean_matches_point_estimate_and_reports_variance(
    survey_df: pd.DataFrame, design: SurveyDesign
) -> None:
    taylor = run_survey_mean(survey_df, design, "y")
    boot = run_survey_mean(survey_df, design, "y", variance_method="bootstrap", replicates=80)
    assert boot.model_metrics["variance_method"] == "bootstrap"
    assert boot.model_metrics["variance"]["method"] == "bootstrap"
    assert boot.model_metrics["variance"]["replicates"] == 80
    assert boot.model_metrics["variance"]["actual_replicates"] == 80
    assert boot.estimates["y"] == pytest.approx(taylor.estimates["y"], rel=1e-9)
    assert boot.standard_errors["y"] > 0
    # Bootstrap SE should be in the same ballpark as Taylor (stochastic but seeded).
    assert boot.standard_errors["y"] == pytest.approx(taylor.standard_errors["y"], rel=0.35)
    assert "variance_method='bootstrap'" in boot.generated_code


def test_jackknife_mean_matches_point_estimate(
    survey_df: pd.DataFrame, design: SurveyDesign
) -> None:
    taylor = run_survey_mean(survey_df, design, "y")
    jk = run_survey_mean(survey_df, design, "y", variance_method="jackknife")
    assert jk.model_metrics["variance_method"] == "jackknife"
    assert jk.model_metrics["variance"]["method"] == "jackknife"
    assert jk.model_metrics["variance"]["actual_replicates"] == 24
    assert jk.estimates["y"] == pytest.approx(taylor.estimates["y"], rel=1e-9)
    assert jk.standard_errors["y"] > 0
    assert jk.standard_errors["y"] == pytest.approx(taylor.standard_errors["y"], rel=0.15)


def test_bootstrap_total_and_proportion(
    survey_df: pd.DataFrame, design: SurveyDesign
) -> None:
    total_taylor = run_survey_total(survey_df, design, "y")
    total_boot = run_survey_total(survey_df, design, "y", variance_method="bootstrap", replicates=60)
    assert total_boot.estimates["y"] == pytest.approx(total_taylor.estimates["y"], rel=1e-9)
    assert total_boot.standard_errors["y"] == pytest.approx(total_taylor.standard_errors["y"], rel=0.35)
    assert total_boot.model_metrics["variance"]["actual_replicates"] == 60

    prop_taylor = run_survey_proportion(survey_df, design, "bin")
    prop_boot = run_survey_proportion(
        survey_df, design, "bin", variance_method="bootstrap", replicates=60
    )
    assert prop_boot.estimates["bin=1"] == pytest.approx(prop_taylor.estimates["bin=1"], rel=1e-9)
    assert prop_boot.standard_errors["bin=1"] == pytest.approx(
        prop_taylor.standard_errors["bin=1"], rel=0.35
    )


def test_jackknife_crosstab_and_domain(
    survey_df: pd.DataFrame, design: SurveyDesign
) -> None:
    ctab = run_survey_crosstab(
        survey_df, design, "row", "col", variance_method="jackknife"
    )
    assert ctab.model_metrics["variance_method"] == "jackknife"
    assert len(ctab.estimates) == 4
    assert sum(ctab.estimates.values()) == pytest.approx(1.0, rel=1e-7)
    assert all(se > 0 for se in ctab.standard_errors.values())

    domain = run_survey_mean(
        survey_df, design, "y", domain="dom", variance_method="bootstrap", replicates=60
    )
    assert set(domain.estimates) == {"dom=D1", "dom=D2"}
    assert domain.model_metrics["variance_method"] == "bootstrap"
    assert all(se > 0 for se in domain.standard_errors.values())


def test_invalid_variance_method_and_replicates(
    survey_df: pd.DataFrame, design: SurveyDesign
) -> None:
    with pytest.raises(InvalidMethodInputError, match="non supportée"):
        run_survey_mean(survey_df, design, "y", variance_method="bayesian")
    with pytest.raises(InvalidMethodInputError, match=">= 2"):
        run_survey_mean(survey_df, design, "y", variance_method="bootstrap", replicates=1)
    with pytest.raises(InvalidMethodInputError, match="ne s'applique"):
        run_survey_mean(survey_df, design, "y", variance_method="taylor", replicates=10)


def test_execute_tool_accepts_variance_method(survey_df: pd.DataFrame) -> None:
    result = execute_tool(
        name="run_survey_mean",
        arguments={
            "variable": "y",
            "variance_method": "bootstrap",
            "replicates": 60,
            "weight": "w",
            "strata": "strata",
            "cluster": "cluster",
        },
        df=survey_df,
    )
    assert result.model_metrics["variance_method"] == "bootstrap"
    assert result.model_metrics["variance"]["actual_replicates"] == 60
