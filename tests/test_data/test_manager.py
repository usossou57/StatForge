"""Tests T27.5 — DataManager (mutations tracées + undo/redo)."""

from __future__ import annotations

import pandas as pd

from app.data.manager import DataManager


def test_apply_edit_logs_and_undo_redo() -> None:
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    mgr = DataManager(df=df.copy())

    new_df = df.copy()
    new_df.loc[0, "a"] = 99
    step = mgr.apply_edit(new_df, operation="manual_edit", params={"source": "test"}, code="# edit")

    assert step is not None
    assert mgr.df.loc[0, "a"] == 99
    assert len(mgr.log.steps) == 1
    assert mgr.can_undo() is True

    assert mgr.undo() is True
    assert mgr.df.loc[0, "a"] == 1
    assert mgr.can_redo() is True

    assert mgr.redo() is True
    assert mgr.df.loc[0, "a"] == 99


def test_apply_edit_noop_when_equal() -> None:
    df = pd.DataFrame({"a": [1]})
    mgr = DataManager(df=df.copy())
    step = mgr.apply_edit(df.copy(), operation="noop")
    assert step is None
    assert len(mgr.log.steps) == 0
