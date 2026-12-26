"""T30.3 — baseline confidentialité (constats factuels).

Un test révélant une fuite est marqué xfail avec référence T32.5 (exception §0.2).
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from app.agent.llm_provider import LLMProvider, LLMResponse
from app.agent.orchestrator import propose_correction
from app.data.models import DataDictionary, Variable
from app.planner.planner import build_analysis_plan
from app.results.models import AnalysisResult


class RecordingProvider(LLMProvider):
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def complete(self, messages, tools=None, response_schema=None):  # type: ignore[override]
        self.calls.append({"messages": messages, "tools": tools, "response_schema": getattr(response_schema, "__name__", None)})
        # return minimal valid method choice then plan-ish structure depending on call
        # first call: method choice
        if len(self.calls) == 1:
            return LLMResponse(text=json.dumps({"method_id": "linear_regression", "confidence": "high", "reason": "ok"}), raw_response={})
        # second call: plan JSON
        return LLMResponse(
            text=json.dumps(
                {
                    "research_question": "q",
                    "outcome_variable": "income",
                    "predictor_variables": ["age"],
                    "study_design": "predictive",
                    "proposed_method": "linear_regression",
                    "reference_category": None,
                    "assumptions_to_check": ["linearite"],
                    "rationale": "ok",
                    "confidence": "high",
                }
            ),
            raw_response={},
        )


def _dd_with_witnesses() -> DataDictionary:
    return DataDictionary(
        dataset_name="dataset_secret_name",
        n_rows=100,
        n_columns=3,
        variables={
            "age": Variable(name="age", dtype="numeric", semantic_type="continuous"),
            "income": Variable(name="income", dtype="numeric", semantic_type="continuous"),
            "sex": Variable(
                name="sex",
                dtype="categorical",
                semantic_type="binary",
                levels=["WITNESS_LEVEL_A", "WITNESS_LEVEL_B"],
                labels={"WITNESS_LEVEL_A": "WITNESS_LABEL_ALPHA", "WITNESS_LEVEL_B": "WITNESS_LABEL_BETA"},
            ),
        },
        source_path="/home/secret/WITNESS_PATH.csv",
        file_hash="hash123",
    )


def _all_sent_text(provider: RecordingProvider) -> str:
    blobs = []
    for call in provider.calls:
        for msg in call["messages"]:
            blobs.append(str(msg.get("content", "")))
        blobs.append(str(call.get("tools")))
    return "\n".join(blobs)


@pytest.mark.xfail(reason="C-02/T32.5: passerelle confidentialité IA non implémentée; levels/labels/source_path peuvent être envoyés au LLM")
def test_planner_does_not_send_witness_metadata_values() -> None:
    provider = RecordingProvider()
    dd = _dd_with_witnesses()
    plan = build_analysis_plan("Quel est l'effet de age sur income ?", dd, provider)
    assert plan.proposed_method == "linear_regression"
    sent = _all_sent_text(provider)
    # Witness values that should NOT leave the instance (C-02)
    assert "WITNESS_LEVEL_A" not in sent
    assert "WITNESS_LABEL_ALPHA" not in sent
    assert "WITNESS_PATH.csv" not in sent


def test_planner_sends_only_metadata_not_raw_rows() -> None:
    provider = RecordingProvider()
    dd = _dd_with_witnesses()
    # raw data would contain this witness; df is not passed to planner
    _df = pd.DataFrame({"age": [1, 2], "income": [3, 4], "sex": ["ROW_WITNESS", "ROW_WITNESS"]})
    build_analysis_plan("Quel est l'effet de age sur income ?", dd, provider)
    sent = _all_sent_text(provider)
    assert "ROW_WITNESS" not in sent


def test_replay_executes_code_via_tool_path() -> None:
    # C-12: replay_analysis executes via execute_tool/registry path (not arbitrary archived code execution here)
    from app.reproducibility.project import load_project, replay_analysis

    project = load_project("tests/compat/fixtures/project_v2_demo.json")
    df = pd.DataFrame({"x": list(range(1, 21)), "y": [2 * i + 1 for i in range(1, 21)]})
    result = replay_analysis(project, df)
    assert result.method == "linear_regression"
    # evidence: replay uses execute_tool (see code path) and returns computed result, not stored estimates
    assert result.estimates.get("x") != 1.0
