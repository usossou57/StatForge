"""Tests T27.1 — catalogue compact et planner 2 étapes."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

from app.agent.catalog import get_method_catalog
from app.agent.llm_provider import LLMResponse
from app.data.models import DataDictionary, Variable
from app.errors import InvalidMethodInputError
from app.planner.models import AnalysisPlan
from app.planner.planner import build_analysis_plan, validate_plan
from app.planner.tool_catalog import get_tool_spec


def _dd() -> DataDictionary:
    return DataDictionary(
        dataset_name="d",
        n_rows=200,
        n_columns=3,
        variables={
            "age": Variable(name="age", dtype="numeric", semantic_type="continuous"),
            "income": Variable(name="income", dtype="numeric", semantic_type="continuous"),
            "sex": Variable(name="sex", dtype="categorical", semantic_type="binary", levels=["M", "F"]),
        },
        source_path="",
        file_hash="",
    )


def test_get_method_catalog_compact_and_filtered() -> None:
    catalog = get_method_catalog(data_dictionary=_dd())
    assert isinstance(catalog, list)
    assert len(catalog) >= 10
    ids = {e["method_id"] for e in catalog}
    assert "linear_regression" in ids
    sample = next(e for e in catalog if e["method_id"] == "linear_regression")
    assert set(sample.keys()) == {"method_id", "label_fr", "family", "assumptions", "engine"}
    # compact: no parameters schema
    assert "parameters" not in sample

    # extras filter excludes unavailable extras
    filtered = get_method_catalog(data_dictionary=_dd(), available_extras={"ml"})
    assert all(e["method_id"] != "kaplan_meier" for e in filtered)


def test_get_method_catalog_filters_by_types_sample_size_and_extras() -> None:
    """T27.8: filtrage par types, taille d'échantillon, extras absents."""
    dd = _dd()

    # types : dictionnaire catégoriel uniquement -> pas de régression linéaire (outcome quantitatif)
    cat_only = DataDictionary(
        dataset_name="cat",
        n_rows=200,
        n_columns=2,
        variables={
            "sex": Variable(name="sex", dtype="categorical", semantic_type="binary", levels=["M", "F"]),
            "group": Variable(name="group", dtype="categorical", semantic_type="nominal", levels=["A", "B"]),
        },
        source_path="",
        file_hash="",
    )
    cat_ids = {e["method_id"] for e in get_method_catalog(data_dictionary=cat_only)}
    assert "linear_regression" not in cat_ids
    assert "chi_square" in cat_ids

    # taille d'échantillon : n_rows trop petit exclut les méthodes avec min_sample_size élevé
    tiny = DataDictionary(
        dataset_name="tiny",
        n_rows=5,
        n_columns=3,
        variables=dd.variables,
        source_path="",
        file_hash="",
    )
    tiny_ids = {e["method_id"] for e in get_method_catalog(data_dictionary=tiny)}
    assert "linear_regression" not in tiny_ids  # min_sample_size > 5

    # extras absents : sans extra survival/ml, les méthodes correspondantes sont absentes
    no_extras = get_method_catalog(data_dictionary=dd, available_extras=set())
    no_extra_ids = {e["method_id"] for e in no_extras}
    assert "kaplan_meier" not in no_extra_ids
    assert "random_forest_classifier" not in no_extra_ids
    # méthode python sans extra reste présente
    assert "linear_regression" in no_extra_ids


def test_get_tool_spec_returns_single_schema() -> None:
    spec = get_tool_spec("linear_regression")
    assert spec is not None
    assert spec["function"]["name"] == "run_linear_regression"
    assert "parameters" in spec["function"]


def test_validate_plan_rejects_unknown_method() -> None:
    plan = AnalysisPlan(
        research_question="q", outcome_variable="income", predictor_variables=["age"], study_design="predictive",
        proposed_method="unknown_method", assumptions_to_check=[], rationale="r", confidence="high")
    try:
        validate_plan(plan)
        raise AssertionError("should have raised")
    except InvalidMethodInputError as exc:
        assert "inconnue" in str(exc).lower()


def test_two_step_planner_uses_compact_catalog_then_single_schema() -> None:
    dd = _dd()
    mock_llm = MagicMock()

    choice = LLMResponse(text=json.dumps({"method_id": "linear_regression", "confidence": "high", "reason": "ok"}), structured_output=None)
    plan = AnalysisPlan(
        research_question="Effet age sur income", outcome_variable="income", predictor_variables=["age"], study_design="predictive",
        proposed_method="linear_regression", assumptions_to_check=["linéarité"], rationale="ok", confidence="high")
    final = LLMResponse(text=plan.model_dump_json(), structured_output=None)
    mock_llm.complete.side_effect = [choice, final]

    result = build_analysis_plan("Effet age sur income", dd, mock_llm)
    assert result.proposed_method == "linear_regression"
    assert mock_llm.complete.call_count == 2

    first_messages = mock_llm.complete.call_args_list[0].kwargs["messages"]
    first_user = first_messages[1]["content"]
    assert "Catalogue compact des méthodes disponibles" in first_user
    assert '"method_id"' in first_user
    assert first_user.count('"parameters"') <= 1

    second_messages = mock_llm.complete.call_args_list[1].kwargs["messages"]
    second_user = second_messages[1]["content"]
    assert "detailed_schema" in second_user
    assert "run_linear_regression" in second_user
    assert second_user.count('"type": "function"') <= 1

def test_t27_2_new_method_registry_only() -> None:
    """Une méthode ajoutée au registre seul est appelable via schema+execute_tool."""
    import pandas as pd

    from app.agent.tools import build_tool_schema, execute_tool
    from app.results.models import AnalysisResult
    from app.statistics.registry import MethodSpec, register_method

    def _dummy(df, x: str, y: int = 1):
        return AnalysisResult(
            method="dummy_t27_2",
            dataset_id="ds",
            variables={"x": {"role": "x"}},
            sample_size=len(df),
            preprocessing=[],
            estimates={"y": float(y)},
            standard_errors={},
            confidence_intervals={},
            p_values={},
            model_metrics={},
            diagnostics=[],
            warnings=["dummy"],
            assumptions_checked=[],
            generated_code="",
            execution_log=[],
            software_versions={},
        )

    spec = MethodSpec(
        method_id="dummy_t27_2",
        label_fr="Dummy T27.2",
        family="test",
        outcome_types=["any"],
        predictor_types=["any"],
        min_sample_size=1,
        assumptions=[],
        reference_impl="test",
        engine="python",
    )
    try:
        register_method(spec, _dummy)
    except Exception:
        pass

    schema = build_tool_schema("dummy_t27_2")
    assert schema["function"]["name"] == "run_dummy_t27_2"
    assert "x" in schema["function"]["parameters"]["properties"]

    df = pd.DataFrame({"a": [1, 2, 3]})
    res = execute_tool("run_dummy_t27_2", {"x": "a", "y": 2}, df=df)
    assert isinstance(res, AnalysisResult)
    assert res.method == "dummy_t27_2"
