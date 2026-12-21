"""Tests T23.6 — méta-analyse (fixed/DL Python, REML R/metafor)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.agent.tools import execute_tool
from app.errors import InvalidMethodInputError
from app.meta.meta_analysis import (
    plot_forest,
    plot_funnel,
    run_meta_analysis,
)
from app.statistics.registry import get_method


def _meta_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "study": [f"S{i+1}" for i in range(10)],
            "yi": [0.2, 0.8, 0.3, 0.9, 0.1, 0.7, 0.4, 0.6, 0.2, 0.5],
            "vi": [0.04, 0.05, 0.03, 0.06, 0.04, 0.05, 0.03, 0.04, 0.05, 0.03],
        }
    )


def _heterogeneous_df() -> pd.DataFrame:
    # Large effects with tiny variances => very high I2
    return pd.DataFrame(
        {
            "study": [f"S{i+1}" for i in range(6)],
            "yi": [-1.0, -0.8, -0.2, 0.2, 0.8, 1.0],
            "vi": [0.001, 0.001, 0.001, 0.001, 0.001, 0.001],
        }
    )


def test_meta_spec_registered() -> None:
    spec, _ = get_method("meta_analysis")
    assert spec.family == "meta"
    assert spec.phase == 23


def test_fixed_effect_statsmodels() -> None:
    df = _meta_df()
    result = run_meta_analysis(df, effect="yi", variance="vi", study_labels="study", model="fixed")
    assert result.method == "meta_analysis"
    assert result.model_metrics["model"] == "fixed"
    assert result.model_metrics["engine"] == "python"
    assert result.model_metrics["method"] == "FE"
    assert result.model_metrics["k"] == 10
    # Reference values from metafor/statsmodels on same data
    assert result.estimates["combined_effect"] == pytest.approx(0.44304635761589406, rel=1e-9)
    assert result.standard_errors["combined_effect"] == pytest.approx(0.06303578296313003, rel=1e-9)
    ci = result.confidence_intervals["combined_effect"]
    assert ci[0] == pytest.approx(0.31949849, rel=1e-6)
    assert ci[1] == pytest.approx(0.56659422, rel=1e-6)
    assert result.model_metrics["tau2"] == pytest.approx(0.0, abs=1e-12)
    assert result.model_metrics["q"] == pytest.approx(14.41699779249447, rel=1e-9)
    assert result.model_metrics["q_df"] == 9
    assert result.model_metrics["q_pvalue"] == pytest.approx(0.10824580854445852, rel=1e-9)
    assert result.p_values["combined_effect"] == pytest.approx(2.087809e-12, rel=1e-6)
    assert "HIGH_HETEROGENEITY" not in [d.code for d in result.diagnostics]


def test_random_dl_statsmodels_matches_metafor() -> None:
    df = _meta_df()
    result = run_meta_analysis(
        df, effect="yi", variance="vi", study_labels="study", model="random", method="DL"
    )
    assert result.model_metrics["engine"] == "python"
    assert result.model_metrics["method"] == "DL"
    # Reference: metafor::rma(yi, vi, method="DL")
    assert result.estimates["combined_effect"] == pytest.approx(0.4518099, rel=1e-6)
    assert result.standard_errors["combined_effect"] == pytest.approx(0.08039538, rel=1e-6)
    ci = result.confidence_intervals["combined_effect"]
    assert ci[0] == pytest.approx(0.2942379, rel=1e-5)
    assert ci[1] == pytest.approx(0.609382, rel=1e-5)
    assert result.model_metrics["tau2"] == pytest.approx(0.02406492, rel=1e-6)
    assert result.model_metrics["i2"] == pytest.approx(37.57369, rel=1e-5)
    assert result.model_metrics["q"] == pytest.approx(14.417, rel=1e-5)
    assert result.p_values["combined_effect"] == pytest.approx(1.911244e-08, rel=1e-5)


def test_random_reml_via_r_matches_metafor() -> None:
    df = _meta_df()
    result = run_meta_analysis(
        df, effect="yi", variance="vi", study_labels="study", model="random", method="REML"
    )
    assert result.model_metrics["engine"] == "r"
    assert result.model_metrics["method"] == "REML"
    # Reference: metafor::rma(yi, vi, method="REML")
    assert result.estimates["combined_effect"] == pytest.approx(0.4510857, rel=1e-6)
    assert result.standard_errors["combined_effect"] == pytest.approx(0.07856689, rel=1e-6)
    ci = result.confidence_intervals["combined_effect"]
    assert ci[0] == pytest.approx(0.2970974, rel=1e-6)
    assert ci[1] == pytest.approx(0.605074, rel=1e-6)
    assert result.p_values["combined_effect"] == pytest.approx(9.388463e-09, rel=1e-5)
    assert result.model_metrics["tau2"] == pytest.approx(0.0212228, rel=1e-5)
    assert result.model_metrics["i2"] == pytest.approx(34.67486, rel=1e-4)
    assert result.model_metrics["q"] == pytest.approx(14.417, rel=1e-5)
    assert result.model_metrics["q_pvalue"] == pytest.approx(0.1082458, rel=1e-5)
    assert result.software_versions.get("metafor") is not None


def test_accepts_se_instead_of_variance() -> None:
    df = _meta_df()
    df["sei"] = np.sqrt(df["vi"])
    result = run_meta_analysis(
        df, effect="yi", se="sei", study_labels="study", model="random", method="REML"
    )
    assert result.estimates["combined_effect"] == pytest.approx(0.4510857, rel=1e-6)
    assert result.model_metrics["tau2"] == pytest.approx(0.0212228, rel=1e-5)


def test_high_heterogeneity_diagnostic() -> None:
    result = run_meta_analysis(
        _heterogeneous_df(), effect="yi", variance="vi", study_labels="study", model="random", method="DL"
    )
    assert result.model_metrics["i2"] > 75
    codes = [d.code for d in result.diagnostics]
    assert "HIGH_HETEROGENEITY" in codes
    finding = next(d for d in result.diagnostics if d.code == "HIGH_HETEROGENEITY")
    assert finding.details["threshold"] == 75.0
    assert "source" in finding.details


def test_validation_errors() -> None:
    df = _meta_df()
    with pytest.raises(InvalidMethodInputError, match="variance.*se|se.*variance"):
        run_meta_analysis(df, effect="yi", study_labels="study")
    with pytest.raises(InvalidMethodInputError, match="non supporté"):
        run_meta_analysis(df, effect="yi", variance="vi", study_labels="study", model="bayesian")
    with pytest.raises(InvalidMethodInputError, match="non supportée"):
        run_meta_analysis(df, effect="yi", variance="vi", study_labels="study", model="random", method="NOPE")
    with pytest.raises(InvalidMethodInputError, match="absente"):
        run_meta_analysis(df, effect="missing", variance="vi", study_labels="study")
    with pytest.raises(InvalidMethodInputError, match="> 0"):
        bad = df.copy()
        bad.loc[0, "vi"] = 0.0
        run_meta_analysis(bad, effect="yi", variance="vi", study_labels="study")
    with pytest.raises(InvalidMethodInputError, match="au moins 2"):
        run_meta_analysis(df.head(1), effect="yi", variance="vi", study_labels="study")


def test_plots_return_figures() -> None:
    result = run_meta_analysis(_meta_df(), effect="yi", variance="vi", study_labels="study", model="random", method="DL")
    fig1 = plot_forest(result)
    fig2 = plot_funnel(result)
    # matplotlib Figure
    from matplotlib.figure import Figure

    assert isinstance(fig1, Figure)
    assert isinstance(fig2, Figure)
    import matplotlib.pyplot as plt

    plt.close(fig1)
    plt.close(fig2)


def test_execute_tool_meta_analysis() -> None:
    df = _meta_df()
    result = execute_tool(
        name="run_meta_analysis",
        arguments={
            "effect": "yi",
            "variance": "vi",
            "study_labels": "study",
            "model": "random",
            "method": "DL",
        },
        df=df,
    )
    assert result.method == "meta_analysis"
    assert result.model_metrics["model"] == "random"
