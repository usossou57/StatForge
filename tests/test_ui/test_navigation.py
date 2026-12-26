"""T33.1 — navigation multipage et rendu des pages sans exception."""

from __future__ import annotations

import ast
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[2]


def test_entrypoint_renders_without_exception() -> None:
    at = AppTest.from_file(str(ROOT / "app/ui/streamlit_app.py"), default_timeout=30)
    at.run()
    assert not at.exception


def test_home_page_renders() -> None:
    at = AppTest.from_file(str(ROOT / "app/ui/pages/home.py"), default_timeout=30)
    at.run()
    assert not at.exception


def test_project_page_renders() -> None:
    at = AppTest.from_file(str(ROOT / "app/ui/pages/project.py"), default_timeout=30)
    at.run()
    assert not at.exception


def test_data_page_renders() -> None:
    at = AppTest.from_file(str(ROOT / "app/ui/pages/data.py"), default_timeout=30)
    at.run()
    assert not at.exception


def test_analyses_page_renders() -> None:
    at = AppTest.from_file(str(ROOT / "app/ui/pages/analyses.py"), default_timeout=30)
    at.run()
    assert not at.exception


def test_results_page_renders() -> None:
    at = AppTest.from_file(str(ROOT / "app/ui/pages/results.py"), default_timeout=30)
    at.run()
    assert not at.exception


def test_state_is_only_session_state_access_point() -> None:
    ui_dir = ROOT / "app" / "ui"
    allowed = {ui_dir / "components" / "state.py"}
    violations: list[str] = []
    for path in sorted(ui_dir.rglob("*.py")):
        if path in allowed:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "session_state":
                violations.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert violations == []
