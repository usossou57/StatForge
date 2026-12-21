"""Gestion centralisée des mutations de données (T27.5).

Toute modification du DataFrame doit passer par ce module pour garantir
la traçabilité (TransformLog) et permettre undo/redo.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from app.data.transform_log import TransformLog, TransformStep


@dataclass
class DataManager:
    """Enveloppe un DataFrame avec journalisation et pile undo/redo."""

    df: pd.DataFrame
    log: TransformLog = field(default_factory=TransformLog)
    _undo_stack: list[tuple[pd.DataFrame, TransformLog]] = field(default_factory=list)
    _redo_stack: list[tuple[pd.DataFrame, TransformLog]] = field(default_factory=list)

    def _snapshot(self) -> tuple[pd.DataFrame, TransformLog]:
        return self.df.copy(), TransformLog.from_json(self.log.to_json())

    def apply_edit(
        self,
        new_df: pd.DataFrame,
        *,
        operation: str,
        params: dict[str, Any] | None = None,
        columns_in: list[str] | None = None,
        columns_out: list[str] | None = None,
        code: str = "# édition manuelle (UI)",
    ) -> TransformStep | None:
        """Applique une modification confirmée et l'enregistre."""
        if new_df.equals(self.df):
            return None
        self._undo_stack.append(self._snapshot())
        self._redo_stack.clear()
        step = TransformStep(
            step_id=f"step_{len(self.log.steps) + 1:03d}",
            operation=operation,
            params=params or {},
            columns_in=columns_in or list(self.df.columns),
            columns_out=columns_out or list(new_df.columns),
            n_rows_before=len(self.df),
            n_rows_after=len(new_df),
            code=code,
        )
        self.log.add(step)
        self.df = new_df
        return step

    def undo(self) -> bool:
        if not self._undo_stack:
            return False
        self._redo_stack.append(self._snapshot())
        self.df, self.log = self._undo_stack.pop()
        return True

    def redo(self) -> bool:
        if not self._redo_stack:
            return False
        self._undo_stack.append(self._snapshot())
        self.df, self.log = self._redo_stack.pop()
        return True

    def can_undo(self) -> bool:
        return bool(self._undo_stack)

    def can_redo(self) -> bool:
        return bool(self._redo_stack)
