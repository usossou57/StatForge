"""Internationalisation minimale FR/EN (T33.3).

Les libellés du registre (``label_fr``) et les messages du moteur restent en
français (A-09) ; cette couche couvre l'interface utilisateur.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

_DEFAULT_LOCALE = "fr"
_LOCALES_DIR = Path(__file__).resolve().parents[1] / "locales"


@lru_cache(maxsize=8)
def _load_locale(locale: str) -> dict[str, str]:
    path = _LOCALES_DIR / f"{locale}.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return {}
    return {str(k): str(v) for k, v in data.items()}


def available_locales() -> list[str]:
    if not _LOCALES_DIR.exists():
        return [_DEFAULT_LOCALE]
    locales = sorted(p.stem for p in _LOCALES_DIR.glob("*.json"))
    return locales or [_DEFAULT_LOCALE]


def t(key: str, locale: str = _DEFAULT_LOCALE, **params: Any) -> str:
    """Traduit une clé UI.

    Repli : locale demandée -> français -> clé brute.
    """
    value = _load_locale(locale).get(key)
    if value is None and locale != _DEFAULT_LOCALE:
        value = _load_locale(_DEFAULT_LOCALE).get(key)
    if value is None:
        value = key
    if params:
        try:
            return value.format(**params)
        except Exception:
            return value
    return value


def clear_cache() -> None:
    """Vide le cache (utile pour les tests)."""
    _load_locale.cache_clear()
