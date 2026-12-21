"""Intégration de la Phase 21 : rôles, registre, outils et codegen.

Couvre la convention de rôles ``duration`` / ``event`` (V2 Phase 21), le
chargement des méthodes dans le registre et l'export des outils, ainsi que
l'exécution autonome des scripts générés.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from app.agent.tools import TOOL_SCHEMAS, execute_tool
from app.data.dictionary_tools import set_variable_metadata
from app.data.models import DataDictionary, Variable
from app.errors import InvalidMethodInputError
from app.results.codegen import generate_reproducible_code, list_codegen_methods
from app.results.models import AnalysisResult
from app.statistics.registry import get_method, list_methods
from app.survival.aft import run_aft
from app.survival.competing import run_cumulative_incidence
from app.survival.cox import run_cox_ph
from app.survival.frailty import run_cox_frailty
from app.survival.km import run_kaplan_meier, run_logrank_test
from app.survival.reliability import run_weibull_reliability
from app.survival.validation import validate_survival_inputs, validate_survival_roles

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "tests" / "benchmarks" / "data" / "survival_demo.csv"

SURVIVAL_METHOD_IDS = {
    "kaplan_meier",
    "logrank_test",
    "cox_ph",
    "aft_regression",
    "competing_risks",
    "weibull_reliability",
    "cox_frailty",
}

SURVIVAL_TOOL_NAMES = {
    "run_kaplan_meier",
    "run_logrank_test",
    "run_cox_ph",
    "run_aft",
    "run_cumulative_incidence",
    "run_weibull_reliability",
    "run_cox_frailty",
}


def _make_dictionary(roles: dict[str, str | None]) -> DataDictionary:
    variables = {
        name: Variable(name=name, dtype="numeric", role=role)
        for name, role in roles.items()
    }
    return DataDictionary(
        dataset_name="demo",
        n_rows=1,
        n_columns=len(variables),
        variables=variables,
        source_path="/tmp/demo.csv",
        file_hash="hash",
    )


@pytest.fixture(scope="module")
def survival_df() -> pd.DataFrame:
    """Jeu de survie partagé avec colonnes entry et cluster."""
    df = pd.read_csv(DATA_PATH)
    rng = np.random.default_rng(11)
    df["entry"] = rng.uniform(0.0, df["time"].to_numpy() * 0.5)
    df["cluster"] = np.repeat(np.arange(1, 41), 4)
    return df


# ============================================================================
# Convention de rôles (Phase 21)
# ============================================================================


def test_validate_survival_roles_accepts_valid_roles() -> None:
    dd = _make_dictionary(
        {
            "time": "duration",
            "event": "event",
            "event_type": "event_type",
            "entry": "entry",
        }
    )
    validate_survival_roles(dd, {"time": "duration", "event": "event"})
    validate_survival_roles(dd, {"time": "duration", "event": "event"})
    # event_type accepte le rôle dédié ou le rôle générique event
    validate_survival_roles(
        dd, {"time": "duration", "event_type": ("event", "event_type")}
    )
    # Un dictionnaire sérialisé en dict doit aussi fonctionner
    serialized = {
        "variables": {
            "time": {"role": "duration"},
            "event": {"role": "event"},
        }
    }
    validate_survival_roles(serialized, {"time": "duration", "event": "event"})


def test_validate_survival_roles_rejects_missing_or_invalid_roles() -> None:
    with pytest.raises(InvalidMethodInputError, match="dictionnaire"):
        validate_survival_roles(None, {"time": "duration"})

    dd_missing = _make_dictionary({"event": "event"})
    with pytest.raises(InvalidMethodInputError, match="absente"):
        validate_survival_roles(dd_missing, {"time": "duration"})

    dd_unassigned = _make_dictionary({"time": None, "event": "event"})
    with pytest.raises(InvalidMethodInputError, match="Rôle non assigné"):
        validate_survival_roles(dd_unassigned, {"time": "duration"})

    dd_wrong = _make_dictionary({"time": "outcome", "event": "event"})
    with pytest.raises(InvalidMethodInputError, match="Rôle non assigné"):
        validate_survival_roles(dd_wrong, {"time": "duration"})

    with pytest.raises(InvalidMethodInputError, match="variables"):
        validate_survival_roles(
            {"variables": "pas_un_mapping"}, {"time": "duration"}
        )


def test_validate_survival_inputs_errors() -> None:
    df = pd.DataFrame({"time": [1.0, 2.0], "event": [0, 1]})
    validate_survival_inputs(df, "time", "event")

    with pytest.raises(InvalidMethodInputError, match="Variables manquantes"):
        validate_survival_inputs(df, "absent", "event")

    df_text = pd.DataFrame({"time": ["a", "b"], "event": [0, 1]})
    with pytest.raises(InvalidMethodInputError, match="numérique"):
        validate_survival_inputs(df_text, "time", "event")

    df_bad_event = pd.DataFrame({"time": [1.0, 2.0], "event": [0, 2]})
    with pytest.raises(InvalidMethodInputError, match="uniquement 0 et 1"):
        validate_survival_inputs(df_bad_event, "time", "event")

    df_event_type = pd.DataFrame({"time": [1.0, 2.0], "event_type": [0, 2]})
    validate_survival_inputs(
        df_event_type, "time", "event_type", binary_event=False
    )

    with pytest.raises(InvalidMethodInputError, match="Variables manquantes"):
        validate_survival_inputs(df, "time", "event", extra_columns=["group"])


def test_set_variable_metadata_accepts_survival_roles() -> None:
    dd = _make_dictionary(
        {
            "time": None,
            "event": None,
            "event_type": None,
            "entry": None,
            "cluster": None,
            "group": None,
            "x1": None,
        }
    )
    roles = {
        "time": "duration",
        "event": "event",
        "event_type": "event_type",
        "entry": "entry",
        "cluster": "cluster",
        "group": "group",
    }
    for variable, role in roles.items():
        dd = set_variable_metadata(dd, variable, role=role)  # type: ignore[arg-type]
        assert dd.variables[variable].role == role

    with pytest.raises(ValueError, match="invalide"):
        set_variable_metadata(dd, "x1", role="invalide")  # type: ignore[arg-type]


# ============================================================================
# Registre, codegen et outils
# ============================================================================


def test_registry_lists_survival_methods() -> None:
    methods = {spec.method_id: spec for spec in list_methods(family="survival")}
    # les alias d'ID (aft, cumulative_incidence) sont acceptés
    assert SURVIVAL_METHOD_IDS <= set(methods)
    for method_id, spec in methods.items():
        assert spec.phase == 21
        assert spec.family == "survival"
        registered_spec, func = get_method(method_id)
        assert registered_spec == spec
        assert callable(func)


def test_codegen_registry_covers_survival_methods() -> None:
    registered = set(list_codegen_methods())
    assert SURVIVAL_METHOD_IDS <= registered

    params_by_method = {
        "kaplan_meier": {
            "duration": "time",
            "event": "event",
            "group": "group",
            "confidence_level": 0.95,
        },
        "logrank_test": {"duration": "time", "event": "event", "group": "group"},
        "cox_ph": {
            "duration": "time",
            "event": "event",
            "predictors": ["x1", "x2"],
            "strata": None,
            "entry": None,
            "penalizer": 0.0,
        },
        "aft_regression": {
            "duration": "time",
            "event": "event",
            "predictors": ["x1", "x2"],
            "distribution": "weibull",
            "penalizer": 0.0,
        },
        "competing_risks": {
            "duration": "cr_time",
            "event_type": "event_type",
            "event_of_interest": 1,
            "group": None,
        },
        "weibull_reliability": {
            "duration": "time",
            "event": "event",
            "confidence_level": 0.95,
        },
        "cox_frailty": {
            "duration": "time",
            "event": "event",
            "predictors": ["x1", "x2"],
            "cluster": "cluster",
            "entry": None,
        },
    }
    for method_id, params in params_by_method.items():
        code = generate_reproducible_code(method_id, params)
        assert isinstance(code, str) and code.strip()
        compile(code, f"<{method_id}>", "exec")


def test_survival_tools_exposed_and_role_validated(
    survival_df: pd.DataFrame,
) -> None:
    tool_names = {schema["function"]["name"] for schema in TOOL_SCHEMAS}
    assert SURVIVAL_TOOL_NAMES <= tool_names

    dd_ok = _make_dictionary({"time": "duration", "event": "event"})
    result = execute_tool(
        "run_kaplan_meier",
        {"duration": "time", "event": "event"},
        df=survival_df,
        data_dictionary=dd_ok,
    )
    assert isinstance(result, AnalysisResult)
    assert result.method == "kaplan_meier"

    # Sans dictionnaire : compatibilité conservée avec les appels existants
    result_without_dd = execute_tool(
        "run_kaplan_meier",
        {"duration": "time", "event": "event"},
        df=survival_df,
    )
    assert isinstance(result_without_dd, AnalysisResult)

    dd_bad = _make_dictionary({"time": "duration", "event": None})
    with pytest.raises(InvalidMethodInputError, match="Rôle non assigné"):
        execute_tool(
            "run_kaplan_meier",
            {"duration": "time", "event": "event"},
            df=survival_df,
            data_dictionary=dd_bad,
        )

    dd_missing = _make_dictionary({"time": "duration"})
    with pytest.raises(InvalidMethodInputError, match="absente"):
        execute_tool(
            "run_kaplan_meier",
            {"duration": "time", "event": "event"},
            df=survival_df,
            data_dictionary=dd_missing,
        )


def test_execute_tool_role_validation_for_competing_event_type(
    survival_df: pd.DataFrame,
) -> None:
    dd = _make_dictionary({"cr_time": "duration", "event_type": "event_type"})
    result = execute_tool(
        "run_cumulative_incidence",
        {
            "duration": "cr_time",
            "event_type": "event_type",
            "event_of_interest": 1,
        },
        df=survival_df,
        data_dictionary=dd,
    )
    assert isinstance(result, AnalysisResult)
    assert result.method == "competing_risks"


@pytest.mark.parametrize(
    ("tool_name", "arguments", "expected_method"),
    [
        pytest.param(
            "run_kaplan_meier",
            {"duration": "time", "event": "event", "group": "group"},
            "kaplan_meier",
            id="kaplan_meier",
        ),
        pytest.param(
            "run_logrank_test",
            {"duration": "time", "event": "event", "group": "group"},
            "logrank_test",
            id="logrank_test",
        ),
        pytest.param(
            "run_cox_ph",
            {"duration": "time", "event": "event", "predictors": ["x1", "x2"]},
            "cox_ph",
            id="cox_ph",
        ),
        pytest.param(
            "run_aft",
            {
                "duration": "time",
                "event": "event",
                "predictors": ["x1", "x2"],
                "distribution": "lognormal",
            },
            "aft_regression",
            id="aft_regression",
        ),
        pytest.param(
            "run_cumulative_incidence",
            {
                "duration": "cr_time",
                "event_type": "event_type",
                "event_of_interest": 1,
            },
            "competing_risks",
            id="competing_risks",
        ),
        pytest.param(
            "run_weibull_reliability",
            {"duration": "time", "event": "event"},
            "weibull_reliability",
            id="weibull_reliability",
        ),
        pytest.param(
            "run_cox_frailty",
            {
                "duration": "time",
                "event": "event",
                "predictors": ["x1", "x2"],
                "cluster": "cluster",
            },
            "cox_frailty",
            id="cox_frailty",
            marks=pytest.mark.r_required,
        ),
    ],
)
def test_execute_tool_dispatches_survival_methods(
    survival_df: pd.DataFrame,
    tool_name: str,
    arguments: dict[str, Any],
    expected_method: str,
) -> None:
    if tool_name == "run_cox_frailty" and shutil.which("Rscript") is None:
        pytest.skip("Rscript indisponible")
    result = execute_tool(tool_name, arguments, df=survival_df)
    assert isinstance(result, AnalysisResult)
    assert result.method == expected_method


# ============================================================================
# Exécution autonome des scripts générés
# ============================================================================


def _build_result_for_codegen(case_id: str, df: pd.DataFrame) -> AnalysisResult:
    if case_id == "kaplan_meier":
        return run_kaplan_meier(df, "time", "event", group="group")
    if case_id == "logrank_test":
        return run_logrank_test(df, "time", "event", "group")
    if case_id == "cox_ph":
        return run_cox_ph(
            df,
            "time",
            "event",
            ["x1", "x2"],
            strata="group",
            entry="entry",
        )
    if case_id == "aft_weibull":
        return run_aft(df, "time", "event", ["x1", "x2"], distribution="weibull")
    if case_id == "aft_lognormal":
        return run_aft(
            df, "time", "event", ["x1", "x2"], distribution="lognormal"
        )
    if case_id == "aft_loglogistic":
        return run_aft(
            df, "time", "event", ["x1", "x2"], distribution="loglogistic"
        )
    if case_id == "competing_risks":
        return run_cumulative_incidence(
            df, "cr_time", "event_type", 1, group="group"
        )
    if case_id == "weibull_reliability":
        return run_weibull_reliability(df, "time", "event")
    if case_id == "cox_frailty":
        return run_cox_frailty(df, "time", "event", ["x1", "x2"], "cluster")
    raise AssertionError(f"Cas inconnu : {case_id}")


@pytest.mark.parametrize(
    "case_id",
    [
        "kaplan_meier",
        "logrank_test",
        "cox_ph",
        "aft_weibull",
        "aft_lognormal",
        "aft_loglogistic",
        "competing_risks",
        "weibull_reliability",
        pytest.param("cox_frailty", marks=pytest.mark.r_required),
    ],
)
def test_generated_survival_code_runs_standalone(
    survival_df: pd.DataFrame, case_id: str
) -> None:
    """Chaque script généré s'exécute seul sur ``donnees.csv`` (T13/DoD)."""
    if case_id == "cox_frailty" and shutil.which("Rscript") is None:
        pytest.skip("Rscript indisponible")

    result = _build_result_for_codegen(case_id, survival_df)
    code = result.generated_code
    assert code.strip()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        survival_df.to_csv(tmp / "donnees.csv", index=False)
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=tmp,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    assert completed.returncode == 0, (
        f"Le script généré pour {case_id} a échoué :\n"
        f"stdout: {completed.stdout[-2000:]}\n"
        f"stderr: {completed.stderr[-2000:]}"
    )
