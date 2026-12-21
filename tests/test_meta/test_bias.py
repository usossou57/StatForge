"""Tests T23.7 — biais de publication et méta-régression (metafor R)."""

from __future__ import annotations

import pandas as pd
import pytest

from app.agent.tools import execute_tool
from app.errors import InvalidMethodInputError
from app.meta.bias import run_egger_test, run_meta_regression, run_trim_and_fill
from app.statistics.registry import get_method


def _meta_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "study": [f"S{i+1}" for i in range(10)],
            "yi": [0.2, 0.8, 0.3, 0.9, 0.1, 0.7, 0.4, 0.6, 0.2, 0.5],
            "vi": [0.04, 0.05, 0.03, 0.06, 0.04, 0.05, 0.03, 0.04, 0.05, 0.03],
            "year": [2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009],
        }
    )


def _small_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "study": ["S1", "S2", "S3", "S4"],
            "yi": [0.2, 0.4, 0.3, 0.5],
            "vi": [0.04, 0.05, 0.03, 0.06],
            "year": [2000, 2001, 2002, 2003],
        }
    )


def test_specs_registered() -> None:
    for method_id in ("meta_egger_test", "meta_trim_fill", "meta_regression"):
        spec, _ = get_method(method_id)
        assert spec.family == "meta"
        assert spec.engine == "r"
        assert spec.phase == 23


def test_egger_test_matches_r() -> None:
    result = run_egger_test(_meta_df(), effect="yi", variance="vi", study_labels="study", method="REML")
    assert result.method == "meta_egger_test"
    assert result.estimates["egger_z"] == pytest.approx(1.524148, rel=1e-5)
    assert result.p_values["egger_test"] == pytest.approx(0.1274718, rel=1e-5)
    assert result.estimates["limit_estimate"] == pytest.approx(-0.5179643, rel=1e-5)
    ci = result.confidence_intervals["limit_estimate"]
    assert ci[0] == pytest.approx(-1.770826, rel=1e-5)
    assert ci[1] == pytest.approx(0.7348974, rel=1e-5)
    assert result.model_metrics["k"] == 10
    # k == 10 => no low-power warning
    assert not any("moins de 10" in w for w in result.warnings)


def test_egger_warns_when_few_studies() -> None:
    result = run_egger_test(_small_df(), effect="yi", variance="vi", study_labels="study")
    assert result.model_metrics["k"] == 4
    assert any("moins de 10" in w.lower() or "moins de 10" in w for w in result.warnings)
    assert any(d.code == "FEW_STUDIES" for d in result.diagnostics)


def test_trim_and_fill_matches_r() -> None:
    result = run_trim_and_fill(_meta_df(), effect="yi", variance="vi", study_labels="study", method="REML")
    assert result.method == "meta_trim_fill"
    assert result.estimates["combined_effect_adjusted"] == pytest.approx(0.4510857, rel=1e-6)
    assert result.standard_errors["combined_effect_adjusted"] == pytest.approx(0.07856689, rel=1e-6)
    ci = result.confidence_intervals["combined_effect_adjusted"]
    assert ci[0] == pytest.approx(0.2970974, rel=1e-6)
    assert ci[1] == pytest.approx(0.605074, rel=1e-6)
    assert result.p_values["combined_effect_adjusted"] == pytest.approx(9.388463e-09, rel=1e-5)
    assert result.model_metrics["k0"] == 0
    assert result.model_metrics["side"] == "left"
    assert result.model_metrics["tau2"] == pytest.approx(0.0212228, rel=1e-5)
    assert result.model_metrics["i2"] == pytest.approx(34.67486, rel=1e-4)
    assert result.model_metrics["q"] == pytest.approx(14.417, rel=1e-5)
    assert len(result.model_metrics["tables"]["studies"]) == 10


def test_meta_regression_matches_r() -> None:
    result = run_meta_regression(
        _meta_df(), effect="yi", variance="vi", study_labels="study", moderators=["year"], method="REML"
    )
    assert result.method == "meta_regression"
    assert result.estimates["intrcpt"] == pytest.approx(-0.1506907, rel=1e-5)
    assert result.estimates["year"] == pytest.approx(0.0003013397, rel=1e-5)
    assert result.standard_errors["intrcpt"] == pytest.approx(58.43691, rel=1e-5)
    assert result.standard_errors["year"] == pytest.approx(0.02915159, rel=1e-5)
    assert result.p_values["year"] == pytest.approx(0.9917524, rel=1e-5)
    assert result.model_metrics["qm"] == pytest.approx(0.0001068534, rel=1e-4)
    assert result.model_metrics["qm_pvalue"] == pytest.approx(0.9917524, rel=1e-5)
    assert result.model_metrics["q"] == pytest.approx(14.38024, rel=1e-5)
    assert result.model_metrics["tau2"] == pytest.approx(0.03103635, rel=1e-5)
    assert result.model_metrics["i2"] == pytest.approx(43.42437, rel=1e-4)
    assert result.model_metrics["r2"] == pytest.approx(0.0, abs=1e-6)
    assert result.model_metrics["moderators"] == ["year"]
    assert any("niveau étude" in w.lower() or "écologique" in w.lower() for w in result.warnings)
    # k == 10 => pas d'avertissement de faible puissance (< 10)
    assert not any("manquent de puissance" in w for w in result.warnings)


def test_meta_regression_few_studies_warning() -> None:
    result = run_meta_regression(
        _small_df(), effect="yi", variance="vi", study_labels="study", moderators=["year"], method="REML"
    )
    assert any("manquent de puissance" in w for w in result.warnings)


def test_validation_errors() -> None:
    df = _meta_df()
    with pytest.raises(InvalidMethodInputError, match="variance.*se|se.*variance|Fournir"):
        run_egger_test(df, effect="yi", study_labels="study")
    with pytest.raises(InvalidMethodInputError, match="moderators"):
        run_meta_regression(df, effect="yi", variance="vi", study_labels="study", moderators=[])
    with pytest.raises(InvalidMethodInputError, match="absente"):
        run_trim_and_fill(df, effect="yi", variance="vi", study_labels="missing")


def test_execute_tool_bias_functions() -> None:
    df = _meta_df()
    eg = execute_tool("run_egger_test", {"effect": "yi", "variance": "vi", "study_labels": "study"}, df=df)
    assert eg.method == "meta_egger_test"
    tf = execute_tool("run_trim_and_fill", {"effect": "yi", "variance": "vi", "study_labels": "study"}, df=df)
    assert tf.method == "meta_trim_fill"
    mr = execute_tool(
        "run_meta_regression",
        {"effect": "yi", "variance": "vi", "study_labels": "study", "moderators": ["year"]},
        df=df,
    )
    assert mr.method == "meta_regression"
