"""Tests T22.7 : prévision et backtesting."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from app.errors import InvalidMethodInputError
from app.timeseries.forecast import forecast_series, run_backtest


def _make_series(n: int = 72, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    y = 10 + 0.1 * t + rng.normal(0, 0.5, n)
    return pd.DataFrame({"date": pd.date_range("2020-01-01", periods=n, freq="MS"), "value": y})


def _make_seasonal(n: int = 96, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    y = 20 + 0.05 * t + 2 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 0.3, n)
    return pd.DataFrame({"date": pd.date_range("2015-01-01", periods=n, freq="MS"), "value": y})


def test_forecast_series_arima_returns_horizon() -> None:
    df = _make_series()
    res = forecast_series({"df": df, "time": "date", "value": "value", "model": "arima", "model_params": {"order": (1, 0, 0)}}, horizon=6)
    assert res.method == "forecast_series"
    assert res.model_metrics["horizon"] == 6
    rows = res.model_metrics["tables"]["forecast"]
    assert len(rows) == 6
    assert [r["horizon"] for r in rows] == [1, 2, 3, 4, 5, 6]
    assert all(math.isfinite(r["forecast"]) for r in rows)
    assert len(res.estimates) == 6


def test_forecast_series_local_level() -> None:
    df = _make_series()
    res = forecast_series({"df": df, "time": "date", "value": "value", "model": "local_level_model"}, horizon=4)
    rows = res.model_metrics["tables"]["forecast"]
    assert len(rows) == 4


def test_backtest_rolling_origin_metrics() -> None:
    df = _make_series(72)
    res = run_backtest(df, "date", "value", model="arima", initial_window=48, horizon=3, step=3, model_params={"order": (1, 0, 0)})
    assert res.method == "backtest_series"
    agg = res.model_metrics["aggregate_metrics"]
    assert agg["n_folds"] > 1
    assert agg["n_predictions"] == agg["n_folds"] * 3
    assert math.isfinite(agg["mae"])
    assert math.isfinite(agg["rmse"])
    assert agg["rmse"] >= 0
    # MAPE may be None only if zeros; this series has no zeros
    assert agg["mape"] is not None
    assert agg["mape"] >= 0
    assert agg["mase"] is not None
    assert agg["mase"] >= 0
    folds = res.model_metrics["tables"]["backtest_folds"]
    assert len(folds) == agg["n_predictions"]
    assert all(math.isfinite(r["error"]) for r in folds)


def test_backtest_no_future_leakage() -> None:
    """Sur une série construite, un backtest qui fuirait le futur donnerait
    une erreur quasi nulle. On vérifie aussi structurellement que chaque pli
    n'utilise que des données d'origine <= origin."""
    df = _make_series(60, seed=42)
    # make a jump at the end to ensure future differs
    df.loc[55:, "value"] = df.loc[55:, "value"] + 50
    res = run_backtest(df, "date", "value", model="arima", initial_window=36, horizon=3, step=3, model_params={"order": (1, 0, 0)})
    folds = res.model_metrics["tables"]["backtest_folds"]
    # structural: all test dates are after the origin's last training point
    dates = pd.to_datetime(df["date"])
    for row in folds:
        origin = row["origin"]
        test_date = pd.Timestamp(row["date"])
        assert test_date >= dates.iloc[origin]
        assert test_date <= dates.iloc[origin + 2]
    # The jump is in future relative to early folds; predictions should not be perfect
    assert res.model_metrics["aggregate_metrics"]["mae"] > 0.1


def test_backtest_mape_guard_with_zeros() -> None:
    # zeros in the test window => MAPE undefined
    df = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=40, freq="MS"), "value": [1.0] * 24 + [0.0] * 16})
    res = run_backtest(df, "date", "value", model="local_level_model", initial_window=24, horizon=2, step=2)
    assert res.model_metrics["aggregate_metrics"]["mape"] is None


def test_backtest_rejects_bad_params() -> None:
    df = _make_series()
    with pytest.raises(InvalidMethodInputError, match="Modèle de prévision non supporté"):
        run_backtest(df, "date", "value", model="xgboost", initial_window=30, horizon=3, step=1)
    with pytest.raises(InvalidMethodInputError, match="Observations insuffisantes"):
        run_backtest(df.head(10), "date", "value", model="arima", initial_window=8, horizon=5, step=1)
    with pytest.raises(InvalidMethodInputError, match="initial_window"):
        run_backtest(df, "date", "value", model="arima", initial_window=0, horizon=3, step=1)
    with pytest.raises(InvalidMethodInputError, match="horizon"):
        forecast_series({"df": df, "time": "date", "value": "value", "model": "arima"}, horizon=0)


def test_backtest_rejects_random_cv_not_exposed() -> None:
    # API has no shuffle/random_cv parameter; only rolling origin args exist.
    df = _make_series()
    res = run_backtest(df, "date", "value", model="local_level_model", initial_window=36, horizon=2, step=2)
    assert "origine glissante" in res.execution_log[1].lower() or "rolling" in res.execution_log[1].lower()
    assert "sans cv aléatoire" in res.execution_log[1].lower()


def test_forecast_rejects_bad_model() -> None:
    df = _make_series()
    with pytest.raises(InvalidMethodInputError, match="non supporté"):
        forecast_series({"df": df, "time": "date", "value": "value", "model": "nope"}, horizon=3)


def test_forecast_and_backtest_holt_winters() -> None:
    df = _make_seasonal(96, seed=2)
    fc = forecast_series(
        {
            "df": df,
            "time": "date",
            "value": "value",
            "model": "holt_winters",
            "model_params": {"trend": "add", "seasonal": "add", "seasonal_periods": 12},
        },
        horizon=4,
    )
    rows = fc.model_metrics["tables"]["forecast"]
    assert len(rows) == 4
    assert all(math.isfinite(r["forecast"]) for r in rows)

    bt = run_backtest(
        df,
        "date",
        "value",
        model="holt_winters",
        initial_window=60,
        horizon=3,
        step=3,
        model_params={"trend": "add", "seasonal": "add", "seasonal_periods": 12},
    )
    agg = bt.model_metrics["aggregate_metrics"]
    assert agg["n_folds"] >= 2
    assert math.isfinite(agg["mae"])
    assert math.isfinite(agg["rmse"])
    assert agg["mape"] is None or agg["mape"] >= 0
    assert agg["mase"] is not None


def test_backtest_metrics_match_r_reference() -> None:
    """Validation croisée R/Python des métriques (référence figée)."""
    import json
    from pathlib import Path

    from app.timeseries.forecast import _mae, _mape, _mase, _rmse

    ref = json.loads(Path("tests/benchmarks/backtest_metrics.json").read_text(encoding="utf-8"))
    params = ref["params"]
    expected = ref["expected"]
    actual = np.asarray(params["actual"], dtype=float)
    predicted = np.asarray(params["predicted"], dtype=float)
    train = np.asarray(params["train"], dtype=float)

    assert math.isclose(_mae(actual, predicted), expected["mae"], rel_tol=0, abs_tol=1e-12)
    assert math.isclose(_rmse(actual, predicted), expected["rmse"], rel_tol=0, abs_tol=1e-12)
    assert math.isclose(_mape(actual, predicted), expected["mape"], rel_tol=0, abs_tol=1e-12)
    assert math.isclose(_mase(actual, predicted, train, seasonality=1), expected["mase"], rel_tol=0, abs_tol=1e-12)

    # Garde-fou MAPE : valeur réelle nulle => None
    assert _mape(np.array([0.0, 1.0, 2.0]), np.array([0.1, 0.9, 2.1])) is None
    assert expected["mape_with_zero_actual"] is None
