"""Contexte d'exécution des services V3."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class RuntimeContext:
    """Contexte d'exécution transmis à chaque service."""

    mode: Literal["desktop", "web"]
    user_id: str
    data_root: Path
    locale: str = "fr"
