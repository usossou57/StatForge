"""T33.3 — internationalisation FR/EN."""

from __future__ import annotations

import json
import re

from app.core.i18n import _DEFAULT_LOCALE, _LOCALES_DIR, clear_cache, t

PARAM_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")


def _load(locale: str) -> dict[str, str]:
    return json.loads((_LOCALES_DIR / f"{locale}.json").read_text(encoding="utf-8"))


def test_locale_files_have_same_keys() -> None:
    fr = _load("fr")
    en = _load("en")
    assert set(fr.keys()) == set(en.keys())


def test_locale_files_have_same_params() -> None:
    fr = _load("fr")
    en = _load("en")
    for key in fr:
        assert PARAM_RE.findall(fr[key]) == PARAM_RE.findall(en[key]), key


def test_t_returns_french_by_default() -> None:
    clear_cache()
    assert t("nav.home") == "Accueil"


def test_t_returns_english() -> None:
    clear_cache()
    assert t("nav.home", "en") == "Home"


def test_t_falls_back_to_french() -> None:
    clear_cache()
    assert t("nav.home", "xx") == "Accueil"


def test_t_falls_back_to_key() -> None:
    clear_cache()
    assert t("missing.key") == "missing.key"


def test_t_formats_params() -> None:
    clear_cache()
    assert t("home.project_created", "fr", name="Demo") == "Projet créé : Demo"
    assert t("home.project_created", "en", name="Demo") == "Project created: Demo"


def test_default_locale_is_french() -> None:
    assert _DEFAULT_LOCALE == "fr"
