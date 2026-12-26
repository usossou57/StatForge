"""T31.1 — Benchmarks de performance (100k / 1M lignes).

Marqué slow. Génère un JSON de résultats avec description machine.
"""

from __future__ import annotations

import json
import os
import platform
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.agent.tools import execute_tool


def _machine() -> dict:
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
    }


def _mem_mb() -> float:
    # ru_maxrss: KB on Linux
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def _make_df(n: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "x1": rng.normal(0, 1, n),
            "x2": rng.normal(5, 2, n),
            "group": rng.choice(["A", "B", "C"], size=n),
            "binary": rng.choice([0, 1], size=n),
            "time": np.arange(n, dtype=float),
        }
    )
    df["y"] = 2 * df["x1"] - 0.5 * df["x2"] + rng.normal(0, 1, n)
    df["y_bin"] = (df["y"] > df["y"].median()).astype(int)
    return df


CASES = [
    ("descriptive", "run_summarize_variables", {"columns": ["x1", "x2", "y"]}),
    ("inference", "run_t_test", {"outcome": "y", "group": "binary"}),
    ("inference", "run_anova", {"outcome": "y", "group": "group"}),
    ("regression", "run_linear_regression", {"outcome": "y", "predictors": ["x1", "x2"]}),
    ("regression", "run_logistic_regression", {"outcome": "y_bin", "predictors": ["x1", "x2"]}),
    ("diagnostic", "run_correlation", {"variables": ["x1", "x2", "y"]}),
]


@pytest.mark.slow
@pytest.mark.parametrize("n_rows", [100_000, 1_000_000])
def test_performance_benchmarks(n_rows: int, tmp_path: Path) -> None:
    df = _make_df(n_rows)
    results = []
    for family, method, args in CASES:
        before_mem = _mem_mb()
        t0 = time.perf_counter()
        err = None
        try:
            res = execute_tool(method, args, df=df)
            ok = res is not None
        except Exception as e:  # noqa: BLE001
            ok = False
            err = str(e)[:300]
        dt = time.perf_counter() - t0
        after_mem = _mem_mb()
        results.append(
            {
                "family": family,
                "method": method,
                "n_rows": n_rows,
                "seconds": round(dt, 4),
                "rss_mb_before": round(before_mem, 2),
                "rss_mb_after": round(after_mem, 2),
                "rss_mb_delta": round(after_mem - before_mem, 2),
                "ok": ok,
                "error": err,
            }
        )
        # garde-fou mémoire (T22): si >4GB RSS, échec explicite
        assert after_mem < 4096, f"Pic mémoire > 4GB: {after_mem:.1f} MB pour {method} n={n_rows}"

    payload = {"machine": _machine(), "results": results}
    out = Path("tests/benchmarks/performance/results.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    # merge by n_rows
    existing = {}
    if out.exists():
        try:
            existing = json.loads(out.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    all_results = [r for r in existing.get("results", []) if r.get("n_rows") != n_rows] + results
    out.write_text(json.dumps({"machine": payload["machine"], "results": all_results}, ensure_ascii=False, indent=2), encoding="utf-8")
    assert all(r["ok"] for r in results), [r for r in results if not r["ok"]]
