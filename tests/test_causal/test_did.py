"""Tests T24.5 — DiD et event study."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.causal.did import run_did, run_event_study


def _did_df(n: int = 500, seed: int = 0, true_effect: float = 2.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    treated = rng.binomial(1, 0.5, size=n)
    post = rng.binomial(1, 0.5, size=n)
    y = 1.0 + 0.5 * treated + 0.3 * post + true_effect * treated * post + rng.normal(scale=1.0, size=n)
    return pd.DataFrame({"y": y, "treated": treated, "post": post, "x": rng.normal(size=n), "cluster": rng.integers(0, 20, size=n)})


def test_did_recovers_effect() -> None:
    df = _did_df()
    res = run_did(df, outcome="y", treated="treated", post="post", covariates=["x"], cluster="cluster")
    assert res.method == "difference_in_differences"
    assert abs(res.estimates["treated_post"] - 2.0) < 0.4
    lo, hi = res.confidence_intervals["treated_post"]
    assert lo < 2.0 < hi
    assert any("tendances parallèles" in w.lower() for w in res.warnings)
    assert any("preuve causale" in w.lower() for w in res.warnings)


def _event_study_df(seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for entity in range(100):
        treated_group = 1 if entity < 50 else 0
        event_time = 5
        for t in range(10):
            rel = t - event_time
            effect = 1.5 if (treated_group == 1 and rel >= 0) else 0.0
            y = 0.5 * treated_group + 0.1 * t + effect + rng.normal(scale=0.5)
            rows.append({"entity": entity, "time": t, "event_time": event_time, "treated_group": treated_group, "y": y})
    return pd.DataFrame(rows)


def test_event_study_pretrend_and_effect() -> None:
    df = _event_study_df()
    res = run_event_study(df, outcome="y", entity="entity", time="time", treated_group="treated_group", event_time="event_time")
    assert res.method == "event_study"
    assert res.model_metrics["pretrend_test_pvalue"] is not None
    # no pre-trend by construction
    assert res.model_metrics["pretrend_test_pvalue"] > 0.05
    # post-treatment coefficients should be positive
    post_coefs = [v for k, v in res.estimates.items() if k.startswith("leadlag_") and not k.startswith("leadlag_m")]
    assert any(v > 0.5 for v in post_coefs)
    assert any("pré-tendances" in w.lower() or "pre" in w.lower() for w in res.warnings)
