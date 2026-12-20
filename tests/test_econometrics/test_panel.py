from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest

from app.econometrics.panel import (
    run_first_difference,
    run_hausman_test,
    run_panel_fixed_effects,
    run_panel_random_effects,
)
from app.errors import InvalidMethodInputError
from app.results.models import AnalysisResult

BENCH = json.loads(Path("tests/benchmarks/panel.json").read_text(encoding="utf-8"))
BENCH_LM = json.loads(Path("tests/benchmarks/panel_linearmodels.json").read_text(encoding="utf-8"))


def _panel_df() -> pd.DataFrame:
    return pd.read_csv("tests/benchmarks/data/panel_balanced.csv")


def test_panel_fixed_effects_matches_r_reference() -> None:
    df = _panel_df()
    res = run_panel_fixed_effects(df, "entity", "time", "y", ["x1", "x2"])
    assert isinstance(res, AnalysisResult)
    assert res.method == "panel_fixed_effects"
    ref = BENCH["expected"]["fixed_effects"]
    for name, expected in ref["coefficients"].items():
        assert math.isclose(res.estimates[name], expected, rel_tol=1e-6, abs_tol=1e-9)
    for name, expected in ref["std_errors"].items():
        assert math.isclose(res.standard_errors[name], expected, rel_tol=1e-6, abs_tol=1e-9)
    assert res.model_metrics["n_obs_used"] == ref["n_obs"]
    assert res.model_metrics["n_entities"] == ref["n_entities"]
    assert res.model_metrics["n_periods"] == ref["n_periods"]
    assert math.isclose(
        res.model_metrics["r_squared_within"], ref["r_squared_within"], rel_tol=1e-6, abs_tol=1e-9
    )


def test_panel_first_difference_matches_r_reference() -> None:
    df = _panel_df()
    res = run_first_difference(df, "entity", "time", "y", ["x1", "x2"])
    assert res.method == "first_difference"
    ref = BENCH["expected"]["first_difference"]
    # FD sans intercept (linearmodels) vs plm(y ~ 0 + x1 + x2, model="fd") => rel=1e-6
    for name, expected in ref["coefficients"].items():
        assert math.isclose(res.estimates[name], expected, rel_tol=1e-6, abs_tol=1e-9)
    assert res.model_metrics["n_obs_used"] == ref["n_obs"]


def test_panel_random_effects_matches_reference() -> None:
    df = _panel_df()
    res = run_panel_random_effects(df, "entity", "time", "y", ["x1", "x2"])
    assert res.method == "panel_random_effects"

    # Oracle numérique déterministe (linearmodels, même moteur) : verrou régression.
    lm = BENCH_LM["expected"]["random_effects"]
    for name, expected in lm["coefficients"].items():
        assert math.isclose(res.estimates[name], expected, rel_tol=1e-9, abs_tol=1e-12)
    for name, expected in lm["std_errors"].items():
        assert math.isclose(res.standard_errors[name], expected, rel_tol=1e-9, abs_tol=1e-12)

    # Cross-check R (plm swar) : estimateur theta différent => tolérance documentée.
    ref = BENCH["expected"]["random_effects_swar"]
    for name, expected in ref["coefficients"].items():
        assert math.isclose(res.estimates[name], expected, rel_tol=5e-2, abs_tol=1e-3)
    assert res.estimates["x1"] > 1.0
    assert res.estimates["x2"] < -0.5
    assert res.model_metrics["n_obs_used"] == ref["n_obs"]


def test_hausman_test_runs_and_is_consistent() -> None:
    df = _panel_df()
    res = run_hausman_test(df, "entity", "time", "y", ["x1", "x2"])
    assert res.method == "hausman_test"
    ref = BENCH["expected"]["hausman"]

    # Oracle numérique déterministe (linearmodels) : verrou régression.
    lm = BENCH_LM["expected"]["hausman"]
    assert res.model_metrics["df"] == lm["df"]
    assert math.isclose(
        float(res.estimates["hausman_statistic"]), lm["statistic"], rel_tol=1e-9, abs_tol=1e-12
    )
    assert math.isclose(float(res.p_values["hausman_p_value"]), lm["p_value"], rel_tol=1e-9, abs_tol=1e-12)

    # Formule : H = (b_fe-b_re)' [Var(fe)-Var(re)]^{-1} (b_fe-b_re), df = nb coeffs communs.
    # Les entrées FE/RE viennent de linearmodels (RE theta GLS != plm swar) => la valeur
    # numérique peut différer de plm::phtest (cross-check R documenté dans panel.json).
    assert res.model_metrics["df"] == ref["df"]
    stat = float(res.estimates["hausman_statistic"])
    assert math.isfinite(stat)
    assert stat >= 0
    assert 0.0 <= float(res.p_values["hausman_p_value"]) <= 1.0
    assert any("exception documentée" in w.lower() for w in res.warnings)

    # Cohérence interne sur les estimations FE/RE utilisées.
    fe = run_panel_fixed_effects(df, "entity", "time", "y", ["x1", "x2"])
    re = run_panel_random_effects(df, "entity", "time", "y", ["x1", "x2"])
    common = ["x1", "x2"]
    assert res.model_metrics["common_parameters"] == common
    assert math.isclose(res.model_metrics["fe_coefficients"]["x1"], fe.estimates["x1"], rel_tol=1e-12)
    assert math.isclose(res.model_metrics["re_coefficients"]["x1"], re.estimates["x1"], rel_tol=1e-12)


def test_panel_rejects_duplicate_entity_time() -> None:
    df = _panel_df()
    df2 = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(InvalidMethodInputError, match="doublons"):
        run_panel_fixed_effects(df2, "entity", "time", "y", ["x1", "x2"])


def test_panel_rejects_bad_cov_type() -> None:
    df = _panel_df()
    with pytest.raises(InvalidMethodInputError, match="cov_type"):
        run_panel_fixed_effects(df, "entity", "time", "y", ["x1", "x2"], cov_type="nope")


def test_panel_clustered_entity_option() -> None:
    df = _panel_df()
    res = run_panel_fixed_effects(df, "entity", "time", "y", ["x1", "x2"], cov_type="clustered", cluster_entity=True)
    assert res.model_metrics["cluster_entity"] is True
    assert "clustered" in str(res.model_metrics["cov_type"]).lower()
