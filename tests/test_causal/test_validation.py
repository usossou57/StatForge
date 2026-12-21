"""T24.8 — Validation causalité : simulations à effet vrai connu + R si disponible."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.causal.did import run_did
from app.causal.gcomp import run_g_computation
from app.causal.matching import run_iptw, run_propensity_matching
from app.causal.mediation import run_mediation
from app.causal.rdd import run_rdd


def _simulate_obs(n: int = 1200, seed: int = 42, true_ate: float = 2.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    p = 1 / (1 + np.exp(-(0.8 * x1 - 0.5 * x2)))
    t = rng.binomial(1, p)
    y = true_ate * t + 1.5 * x1 - 0.8 * x2 + rng.normal(scale=1.0, size=n)
    return pd.DataFrame({"t": t, "y": y, "x1": x1, "x2": x2})


def _has_r_package(pkg: str) -> bool:
    proc = subprocess.run(
        ["Rscript", "-e", f".libPaths(c('/tmp/opencode/Rlib', .libPaths())); cat(requireNamespace('{pkg}', quietly=TRUE))"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() == "TRUE"


def test_matching_recovers_known_effect() -> None:
    df = _simulate_obs()
    res = run_propensity_matching(df, treatment="t", outcome="y", covariates=["x1", "x2"], caliper=0.2, ratio=1, random_state=0)
    assert abs(res.estimates["att"] - 2.0) < 0.5
    assert abs(res.estimates["ate"] - 2.0) < 0.5


def test_iptw_recovers_known_effect() -> None:
    df = _simulate_obs()
    res = run_iptw(df, treatment="t", outcome="y", covariates=["x1", "x2"], stabilized=True, random_state=0)
    assert abs(res.estimates["ate"] - 2.0) < 0.4
    assert abs(res.estimates["att"] - 2.0) < 0.8


def test_g_computation_recovers_known_effect() -> None:
    df = _simulate_obs()
    res = run_g_computation(df, treatment="t", outcome="y", covariates=["x1", "x2"], family="gaussian")
    assert abs(res.estimates["ate"] - 2.0) < 0.25
    assert abs(res.estimates["att"] - 2.0) < 0.35


def test_did_recovers_known_effect() -> None:
    rng = np.random.default_rng(0)
    n = 1000
    treated = rng.binomial(1, 0.5, size=n)
    post = rng.binomial(1, 0.5, size=n)
    y = 1.0 + 0.5 * treated + 0.3 * post + 2.0 * treated * post + rng.normal(scale=1.0, size=n)
    df = pd.DataFrame({"y": y, "treated": treated, "post": post})
    res = run_did(df, outcome="y", treated="treated", post="post")
    assert abs(res.estimates["treated_post"] - 2.0) < 0.3


def test_rdd_recovers_known_effect() -> None:
    rng = np.random.default_rng(0)
    n = 1500
    x = rng.uniform(-1, 1, n)
    y = 2.0 * (x >= 0).astype(float) + 0.5 * x + rng.normal(scale=0.5, size=n)
    df = pd.DataFrame({"x": x, "y": y})
    res = run_rdd(df, outcome="y", running_variable="x", cutoff=0.0)
    assert abs(res.estimates["rdd_effect_robust"] - 2.0) < 0.25


def test_mediation_recovers_known_effects() -> None:
    rng = np.random.default_rng(0)
    n = 1000
    x = rng.normal(size=n)
    treatment = rng.binomial(1, 0.5, size=n).astype(float)
    mediator = 0.5 * treatment + 0.3 * x + rng.normal(scale=1.0, size=n)
    outcome = 0.4 * treatment + 0.8 * mediator + 0.2 * x + rng.normal(scale=1.0, size=n)
    df = pd.DataFrame({"treatment": treatment, "mediator": mediator, "outcome": outcome, "x": x})
    res = run_mediation(df, outcome="outcome", treatment="treatment", mediator="mediator", covariates=["x"])
    assert abs(res.estimates["acme"] - 0.4) < 0.2
    assert abs(res.estimates["ade"] - 0.4) < 0.2


@pytest.mark.skipif(not _has_r_package("MatchIt"), reason="MatchIt R non disponible")
def test_matching_close_to_matchit() -> None:
    df = _simulate_obs(n=400, seed=123, true_ate=1.5)
    res = run_propensity_matching(df, treatment="t", outcome="y", covariates=["x1", "x2"], caliper=0.2, ratio=1, random_state=0)
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "data.csv"
        out_path = Path(tmp) / "out.json"
        script = Path(tmp) / "script.R"
        df.to_csv(csv_path, index=False)
        script.write_text(
            f"""
.libPaths(c('/tmp/opencode/Rlib', .libPaths()))
suppressPackageStartupMessages({{library(MatchIt); library(jsonlite)}})
df <- read.csv('{csv_path.as_posix()}')
m <- matchit(t ~ x1 + x2, data=df, method='nearest', caliper=0.2)
md <- match.data(m)
fit <- lm(y ~ t, data=md, weights=weights)
out <- list(estimate=as.numeric(coef(fit)['t']), n=as.integer(nrow(md)))
write_json(out, '{out_path.as_posix()}', auto_unbox=TRUE, digits=NA)
""",
            encoding="utf-8",
        )
        proc = subprocess.run(["Rscript", str(script)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
        r = json.loads(out_path.read_text(encoding="utf-8"))
    # Both should recover the simulated effect in a reasonable interval.
    assert abs(float(r["estimate"]) - 1.5) < 0.6
    assert abs(res.estimates["att"] - float(r["estimate"])) < 0.8
