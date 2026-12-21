"""T23.8 — Validation croisée R (metafor).

Tolérances : estimations ponctuelles rel=1e-6 ; variances rel=1e-4.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from app.meta.bias import run_egger_test, run_trim_and_fill
from app.meta.meta_analysis import run_meta_analysis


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


def _meta_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "study": [f"S{i+1}" for i in range(10)],
            "yi": [0.2, 0.8, 0.3, 0.9, 0.1, 0.7, 0.4, 0.6, 0.2, 0.5],
            "vi": [0.04, 0.05, 0.03, 0.06, 0.04, 0.05, 0.03, 0.04, 0.05, 0.03],
        }
    )


def test_rma_reml_matches_r() -> None:
    r = _run_r_json(
        r"""
.libPaths(c('/tmp/opencode/Rlib', .libPaths()))
suppressPackageStartupMessages({library(metafor); library(jsonlite)})
yi <- c(0.2,0.8,0.3,0.9,0.1,0.7,0.4,0.6,0.2,0.5)
vi <- c(0.04,0.05,0.03,0.06,0.04,0.05,0.03,0.04,0.05,0.03)
fit <- rma(yi=yi, vi=vi, method='REML')
out <- list(estimate=as.numeric(fit$b), se=as.numeric(fit$se), var=as.numeric(fit$se^2),
            tau2=as.numeric(fit$tau2), i2=as.numeric(fit$I2), q=as.numeric(fit$QE), p=as.numeric(fit$pval))
write_json(out, commandArgs(trailingOnly=TRUE)[1], auto_unbox=TRUE, digits=NA)
"""
    )
    result = run_meta_analysis(_meta_df(), effect="yi", variance="vi", study_labels="study", model="random", method="REML")
    assert result.estimates["combined_effect"] == pytest.approx(r["estimate"], rel=1e-6)
    assert result.standard_errors["combined_effect"] == pytest.approx(r["se"], rel=1e-6)
    assert (result.standard_errors["combined_effect"] ** 2) == pytest.approx(r["var"], rel=1e-4)
    assert result.model_metrics["tau2"] == pytest.approx(r["tau2"], rel=1e-4)
    assert result.model_metrics["q"] == pytest.approx(r["q"], rel=1e-6)


def test_regtest_matches_r() -> None:
    r = _run_r_json(
        r"""
.libPaths(c('/tmp/opencode/Rlib', .libPaths()))
suppressPackageStartupMessages({library(metafor); library(jsonlite)})
yi <- c(0.2,0.8,0.3,0.9,0.1,0.7,0.4,0.6,0.2,0.5)
vi <- c(0.04,0.05,0.03,0.06,0.04,0.05,0.03,0.04,0.05,0.03)
fit <- rma(yi=yi, vi=vi, method='REML')
eg <- regtest(fit)
out <- list(z=as.numeric(eg$zval), p=as.numeric(eg$pval), limit=as.numeric(eg$fit$b[1]),
            limit_ci_lb=as.numeric(eg$ci.lb), limit_ci_ub=as.numeric(eg$ci.ub))
write_json(out, commandArgs(trailingOnly=TRUE)[1], auto_unbox=TRUE, digits=NA)
"""
    )
    result = run_egger_test(_meta_df(), effect="yi", variance="vi", study_labels="study", method="REML")
    assert result.estimates["egger_z"] == pytest.approx(r["z"], rel=1e-6)
    assert result.p_values["egger_test"] == pytest.approx(r["p"], rel=1e-6)
    assert result.estimates["limit_estimate"] == pytest.approx(r["limit"], rel=1e-6)


def test_trimfill_matches_r() -> None:
    r = _run_r_json(
        r"""
.libPaths(c('/tmp/opencode/Rlib', .libPaths()))
suppressPackageStartupMessages({library(metafor); library(jsonlite)})
yi <- c(0.2,0.8,0.3,0.9,0.1,0.7,0.4,0.6,0.2,0.5)
vi <- c(0.04,0.05,0.03,0.06,0.04,0.05,0.03,0.04,0.05,0.03)
fit <- rma(yi=yi, vi=vi, method='REML')
tf <- trimfill(fit)
out <- list(estimate=as.numeric(tf$b), se=as.numeric(tf$se), var=as.numeric(tf$se^2),
            tau2=as.numeric(tf$tau2), k0=as.integer(tf$k0), q=as.numeric(tf$QE))
write_json(out, commandArgs(trailingOnly=TRUE)[1], auto_unbox=TRUE, digits=NA)
"""
    )
    result = run_trim_and_fill(_meta_df(), effect="yi", variance="vi", study_labels="study", method="REML")
    assert result.estimates["combined_effect_adjusted"] == pytest.approx(r["estimate"], rel=1e-6)
    assert result.standard_errors["combined_effect_adjusted"] == pytest.approx(r["se"], rel=1e-6)
    assert (result.standard_errors["combined_effect_adjusted"] ** 2) == pytest.approx(r["var"], rel=1e-4)
    assert result.model_metrics["tau2"] == pytest.approx(r["tau2"], rel=1e-4)
    assert result.model_metrics["k0"] == r["k0"]
    assert result.model_metrics["q"] == pytest.approx(r["q"], rel=1e-6)
