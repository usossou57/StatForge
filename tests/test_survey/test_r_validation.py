"""T23.8 — Validation croisée R (survey).

Tolérances : estimations ponctuelles rel=1e-6 ; variances rel=1e-4.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.survey.calibration import run_poststratification, run_raking
from app.survey.design import SurveyDesign
from app.survey.estimates import run_survey_mean
from app.survey.models import run_survey_glm


def _run_r_json(r_code: str) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "script.R"
        out = Path(tmp) / "out.json"
        script.write_text(r_code, encoding="utf-8")
        proc = subprocess.run(
            ["Rscript", str(script), str(out)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
        return json.loads(out.read_text(encoding="utf-8"))


def _survey_df() -> pd.DataFrame:
    rng = np.random.default_rng(2025)
    n = 240
    cluster_id = np.repeat(np.arange(1, 25), 10)
    strata = np.where(cluster_id <= 12, "A", "B")
    cat1 = np.tile(["A", "B"], n // 2)
    return pd.DataFrame(
        {
            "w": rng.uniform(10.0, 20.0, size=n),
            "strata": strata,
            "cluster": cluster_id.astype(float),
            "y": rng.normal(10.0, 2.0, size=n),
            "x": rng.normal(0.0, 1.0, size=n),
            "cat1": cat1,
        }
    )


def test_svymean_matches_r(tmp_path: Path) -> None:
    df = _survey_df()
    csv_path = tmp_path / "data.csv"
    df.to_csv(csv_path, index=False)

    r = _run_r_json(
        f"""
.libPaths(c('/tmp/opencode/Rlib', .libPaths()))
suppressPackageStartupMessages({{library(survey); library(jsonlite)}})
df <- read.csv('{csv_path.as_posix()}', stringsAsFactors=FALSE)
des <- svydesign(ids=~cluster, strata=~strata, weights=~w, data=df)
m <- svymean(~y, des)
ci <- confint(m)
out <- list(estimate=as.numeric(coef(m)), se=as.numeric(SE(m)), var=as.numeric(vcov(m)),
            ci_low=as.numeric(ci[1,1]), ci_high=as.numeric(ci[1,2]))
write_json(out, commandArgs(trailingOnly=TRUE)[1], auto_unbox=TRUE, digits=NA)
"""
    )

    result = run_survey_mean(df, SurveyDesign(weight="w", strata="strata", cluster="cluster"), "y")
    assert result.estimates["y"] == pytest.approx(r["estimate"], rel=1e-6)
    assert result.standard_errors["y"] == pytest.approx(r["se"], rel=1e-6)
    # variance tolerance rel=1e-4
    assert (result.standard_errors["y"] ** 2) == pytest.approx(r["var"], rel=1e-4)
    ci = result.confidence_intervals["y"]
    assert ci[0] == pytest.approx(r["ci_low"], rel=1e-6)
    assert ci[1] == pytest.approx(r["ci_high"], rel=1e-6)


def test_svyglm_matches_r(tmp_path: Path) -> None:
    df = _survey_df()
    csv_path = tmp_path / "data.csv"
    df.to_csv(csv_path, index=False)

    r = _run_r_json(
        f"""
.libPaths(c('/tmp/opencode/Rlib', .libPaths()))
suppressPackageStartupMessages({{library(survey); library(jsonlite)}})
df <- read.csv('{csv_path.as_posix()}', stringsAsFactors=FALSE)
des <- svydesign(ids=~cluster, strata=~strata, weights=~w, data=df)
fit <- svyglm(y ~ x, design=des, family=gaussian())
s <- summary(fit)
co <- coef(s)
out <- list(
  terms=rownames(co),
  estimates=as.numeric(co[,1]),
  ses=as.numeric(co[,2]),
  vars=as.numeric(co[,2]^2),
  pvals=as.numeric(co[,4])
)
write_json(out, commandArgs(trailingOnly=TRUE)[1], auto_unbox=TRUE, digits=NA)
"""
    )

    result = run_survey_glm(
        df,
        SurveyDesign(weight="w", strata="strata", cluster="cluster"),
        outcome="y",
        predictors=["x"],
        family="gaussian",
    )
    for term, est, se, var, pval in zip(r["terms"], r["estimates"], r["ses"], r["vars"], r["pvals"], strict=False):
        assert result.estimates[term] == pytest.approx(est, rel=1e-6)
        assert result.standard_errors[term] == pytest.approx(se, rel=1e-6)
        assert (result.standard_errors[term] ** 2) == pytest.approx(var, rel=1e-4)
        assert result.p_values[term] == pytest.approx(pval, rel=1e-6)


def test_poststratify_matches_r(tmp_path: Path) -> None:
    df = _survey_df()
    csv_path = tmp_path / "data.csv"
    df.to_csv(csv_path, index=False)
    population = {"A": 400.0, "B": 800.0}

    r = _run_r_json(
        f"""
.libPaths(c('/tmp/opencode/Rlib', .libPaths()))
suppressPackageStartupMessages({{library(survey); library(jsonlite)}})
df <- read.csv('{csv_path.as_posix()}', stringsAsFactors=FALSE)
df$cat1 <- as.character(df$cat1)
des <- svydesign(ids=~cluster, strata=~strata, weights=~w, data=df)
pop <- data.frame(cat1=c('A','B'), Freq=c(400,800))
ps <- postStratify(des, ~cat1, pop)
out <- list(weights=as.numeric(weights(ps)), total=sum(weights(ps)))
write_json(out, commandArgs(trailingOnly=TRUE)[1], auto_unbox=TRUE, digits=NA)
"""
    )

    result = run_poststratification(df, SurveyDesign(weight="w", strata="strata", cluster="cluster"), "cat1", population)
    # apply weights and compare
    from app.survey.calibration import apply_calibrated_weights

    calibrated = apply_calibrated_weights(df, result)
    got = calibrated["w_calibrated"].to_numpy(dtype=float)
    expected = np.array(r["weights"], dtype=float)
    # point estimates / weights: rel=1e-6
    assert got == pytest.approx(expected, rel=1e-6)
    assert float(got.sum()) == pytest.approx(r["total"], rel=1e-6)


def test_rake_matches_r(tmp_path: Path) -> None:
    df = _survey_df()
    csv_path = tmp_path / "data.csv"
    df.to_csv(csv_path, index=False)

    r = _run_r_json(
        f"""
.libPaths(c('/tmp/opencode/Rlib', .libPaths()))
suppressPackageStartupMessages({{library(survey); library(jsonlite)}})
df <- read.csv('{csv_path.as_posix()}', stringsAsFactors=FALSE)
df$cat1 <- as.character(df$cat1)
df$strata <- as.character(df$strata)
des <- svydesign(ids=~cluster, strata=~strata, weights=~w, data=df)
pop1 <- data.frame(cat1=c('A','B'), Freq=c(400,800))
pop2 <- data.frame(strata=c('A','B'), Freq=c(500,700))
rk <- rake(des, list(~cat1, ~strata), list(pop1, pop2))
out <- list(weights=as.numeric(weights(rk)), total=sum(weights(rk)))
write_json(out, commandArgs(trailingOnly=TRUE)[1], auto_unbox=TRUE, digits=NA)
"""
    )

    result = run_raking(
        df,
        SurveyDesign(weight="w", strata="strata", cluster="cluster"),
        margins={"cat1": {"A": 400.0, "B": 800.0}, "strata": {"A": 500.0, "B": 700.0}},
        max_iterations=100,
        epsilon=1e-8,
    )
    from app.survey.calibration import apply_calibrated_weights

    calibrated = apply_calibrated_weights(df, result)
    got = calibrated["w_calibrated"].to_numpy(dtype=float)
    expected = np.array(r["weights"], dtype=float)
    assert got == pytest.approx(expected, rel=1e-6)
    assert float(got.sum()) == pytest.approx(r["total"], rel=1e-6)
