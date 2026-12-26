"""T30.2 — tests de compatibilité des signatures/contrats (figés tels qu'ils existent)."""

from __future__ import annotations

import dataclasses
import inspect

from app.agent.llm_provider import LLMProvider, LLMResponse
from app.agent.orchestrator import propose_correction
from app.agent.tools import build_tool_schema, execute_tool
from app.data.models import DataDictionary, Variable
from app.data.transform_log import TransformLog, TransformStep
from app.errors import (
    DependencyMissingError,
    InvalidMethodInputError,
    StatisticalIDEError,
)
from app.planner.models import AnalysisPlan
from app.planner.planner import build_analysis_plan
from app.reproducibility.project import (
    AnalysisProject,
    build_project_from_analysis,
    load_project,
    replay_analysis,
    save_analysis,
)
from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, get_method, list_methods, register_method


def test_v1_core_signatures_frozen() -> None:
    assert inspect.signature(build_analysis_plan).parameters.keys() == {
        "question",
        "data_dictionary",
        "llm",
    }
    assert inspect.signature(execute_tool).parameters.keys() == {
        "name",
        "arguments",
        "df",
        "result",
        "data_dictionary",
    }
    assert inspect.signature(build_tool_schema).parameters.keys() == {"method_id"}
    assert inspect.signature(propose_correction).parameters.keys() == {"diagnostics", "plan"}


def test_llm_contract_frozen() -> None:
    sig = inspect.signature(LLMProvider.complete)
    assert list(sig.parameters.keys()) == ["self", "messages", "tools", "response_schema"]
    fields = [f.name for f in dataclasses.fields(LLMResponse)]
    assert fields == ["text", "tool_calls", "structured_output", "raw_response"]


def test_data_models_frozen() -> None:
    var_fields = [f.name for f in dataclasses.fields(Variable)]
    assert var_fields == [
        "name",
        "label",
        "dtype",
        "semantic_type",
        "levels",
        "labels",
        "missing_values",
        "role",
        "reference_category",
        "weight",
        "metadata",
    ]
    dd_fields = [f.name for f in dataclasses.fields(DataDictionary)]
    assert dd_fields == [
        "dataset_name",
        "n_rows",
        "n_columns",
        "variables",
        "source_path",
        "file_hash",
    ]


def test_analysis_result_contract_frozen() -> None:
    # AnalysisResult is a core V1 contract (frozen as currently implemented)
    fields = [f.name for f in dataclasses.fields(AnalysisResult)]
    # freeze key stable fields (full set as currently present)
    assert "method" in fields
    assert "estimates" in fields
    assert "p_values" in fields
    assert "diagnostics" in fields
    assert "generated_code" in fields
    assert "software_versions" in fields
    # ensure no accidental rename of core fields
    for required in [
        "method",
        "dataset_id",
        "variables",
        "sample_size",
        "preprocessing",
        "estimates",
        "standard_errors",
        "confidence_intervals",
        "p_values",
        "model_metrics",
        "diagnostics",
        "warnings",
        "assumptions_checked",
        "generated_code",
        "execution_log",
        "software_versions",
    ]:
        assert required in fields


def test_project_contract_frozen() -> None:
    fields = [f.name for f in dataclasses.fields(AnalysisProject)]
    assert "project_id" in fields
    assert "research_question" in fields
    assert "proposed_method" in fields
    assert "software_versions" in fields
    assert "generated_code" in fields
    assert inspect.signature(build_project_from_analysis).parameters.keys() == {
        "result",
        "research_question",
        "dataset_name",
        "dataset_hash",
        "dataset_rows",
        "dataset_columns",
        "plan",
        "project_id",
    }
    assert inspect.signature(save_analysis).parameters.keys() == {"project", "output_dir"}
    assert inspect.signature(load_project).parameters.keys() == {"project_path"}
    assert inspect.signature(replay_analysis).parameters.keys() == {"project", "df"}


def test_registry_contract_frozen() -> None:
    spec_fields = [f.name for f in dataclasses.fields(MethodSpec)]
    for required in [
        "method_id",
        "label_fr",
        "family",
        "outcome_types",
        "predictor_types",
        "min_sample_size",
        "assumptions",
        "reference_impl",
        "engine",
    ]:
        assert required in spec_fields
    assert inspect.signature(register_method).parameters.keys() == {"spec", "func"}
    assert inspect.signature(get_method).parameters.keys() == {"method_id"}
    assert inspect.signature(list_methods).parameters.keys() == {"family"}


def test_transform_log_contract_frozen() -> None:
    step_fields = [f.name for f in dataclasses.fields(TransformStep)]
    assert step_fields == [
        "step_id",
        "operation",
        "params",
        "columns_in",
        "columns_out",
        "n_rows_before",
        "n_rows_after",
        "code",
        "created_at",
    ]
    assert [f.name for f in dataclasses.fields(TransformLog)] == ["steps"]


def test_errors_contract_frozen() -> None:
    assert issubclass(InvalidMethodInputError, StatisticalIDEError)
    assert issubclass(DependencyMissingError, StatisticalIDEError)


def test_registered_method_ids_frozen() -> None:
    ids = [m.method_id for m in list_methods()]
    # figé: le registre contient ces IDs cœur (le total peut varier selon imports déjà effectués)
    assert len(ids) >= 80
    for required in [
        "linear_regression",
        "logistic_regression",
        "multinomial_logistic_regression",
        "firth_logistic",
        "chi_square",
        "t_test",
        "anova",
        "kaplan_meier",
        "arima",
    ]:
        assert required in ids
