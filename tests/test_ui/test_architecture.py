"""Tests d'architecture AST de T32.4."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UI_DIR = ROOT / "app" / "ui"
SERVICES_DIR = ROOT / "app" / "services"

FORBIDDEN_UI_PREFIXES = (
    "app.statistics",
    "app.data",
    "app.diagnostics",
    "app.planner",
    "app.agent",
    "app.results",
    "app.reproducibility",
    "app.reports",
    "app.security",
    "app.r_bridge",
    "app.causal",
    "app.econometrics",
    "app.meta",
    "app.ml",
    "app.multivariate",
    "app.survey",
    "app.survival",
    "app.timeseries",
)

FORBIDDEN_UI_IO_CALLS = {
    "read_csv",
    "read_excel",
    "read_sav",
    "read_text",
    "write_text",
    "NamedTemporaryFile",
}


def _iter_imports(path: Path) -> list[tuple[str, int]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.append((alias.name, node.lineno))
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.append((node.module, node.lineno))
    return modules


def _iter_calls(path: Path) -> list[tuple[str, int]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    calls: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                calls.append((func.id, node.lineno))
            elif isinstance(func, ast.Attribute):
                calls.append((func.attr, node.lineno))
    return calls


def test_ui_imports_no_calculation_module() -> None:
    violations: list[str] = []
    for path in sorted(UI_DIR.rglob("*.py")):
        for module, lineno in _iter_imports(path):
            if module.startswith(FORBIDDEN_UI_PREFIXES):
                violations.append(f"{path.relative_to(ROOT)}:{lineno} importe {module}")
    assert violations == []


def test_ui_imports_only_services_and_core_app_layers() -> None:
    violations: list[str] = []
    for path in sorted(UI_DIR.rglob("*.py")):
        for module, lineno in _iter_imports(path):
            if not module.startswith("app."):
                continue
            # UI may depend on services/core and on its own UI modules.
            allowed = module.startswith(("app.services", "app.core", "app.ui"))
            if not allowed:
                violations.append(f"{path.relative_to(ROOT)}:{lineno} importe {module}")
    assert violations == []


def test_ui_has_no_direct_datafile_io() -> None:
    violations: list[str] = []
    for path in sorted(UI_DIR.rglob("*.py")):
        for call, lineno in _iter_calls(path):
            if call in FORBIDDEN_UI_IO_CALLS or call == "open":
                violations.append(f"{path.relative_to(ROOT)}:{lineno} appelle {call}")
    assert violations == []


def test_services_never_import_streamlit() -> None:
    violations: list[str] = []
    for path in sorted(SERVICES_DIR.rglob("*.py")):
        for module, lineno in _iter_imports(path):
            if module == "streamlit" or module.startswith("streamlit."):
                violations.append(f"{path.relative_to(ROOT)}:{lineno} importe {module}")
    assert violations == []


def test_ui_references_no_statistical_engine() -> None:
    forbidden_names = {
        "build_data_dictionary",
        "profile_dataset",
        "run_sandboxed",
        "generate_report",
        "generate_coefficient_plot",
        "save_analysis",
        "append_to_history",
        "read_csv",
        "read_excel",
        "read_sav",
    }
    forbidden_modules = {"app.reports.generator", "app.reports.visualizer"}
    violations: list[str] = []
    for path in sorted(UI_DIR.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in forbidden_names:
                violations.append(
                    f"{path.relative_to(ROOT)}:{node.lineno} référence {node.id}"
                )
            elif isinstance(node, ast.Attribute) and node.attr in forbidden_names:
                # Les appels doivent passer par les services (ex.
                # reports_service.generate_report), pas par un moteur direct.
                value = node.value
                is_service_attr = (
                    isinstance(value, ast.Name)
                    and value.id.endswith("_service")
                )
                if not is_service_attr:
                    violations.append(
                        f"{path.relative_to(ROOT)}:{node.lineno} appelle "
                        f"{node.attr} hors service"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module in forbidden_modules:
                violations.append(
                    f"{path.relative_to(ROOT)}:{node.lineno} importe {node.module}"
                )
    assert violations == []
