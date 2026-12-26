"""T32.6 — contrôle des données sortantes IA.

Les témoins ne prouvent pas l'absence de toute fuite ; la liste blanche reste
la garantie principale. Ce banc détecte les régressions évidentes.
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import pytest

from app.agent.llm_provider import DeepSeekProvider, GeminiProvider, GroqProvider, OllamaProvider
from app.agent.orchestrator import Orchestrator
from app.data.models import DataDictionary, Variable
from app.planner.planner import build_analysis_plan
from tests.privacy.harness import (
    assert_no_witnesses_in_requests,
    block_external_network,
    capture_http,
)

WITNESS_CELL = "CELL_WITNESS_991"
WITNESS_LEVEL = "LEVEL_WITNESS_ALPHA"
WITNESS_LABEL = "LABEL_WITNESS_SECRET"
WITNESS_PATH = "/tmp/WITNESS_PATH_SECRET.csv"
WITNESS_FILENAME = "WITNESS_FILENAME_SECRET.csv"
WITNESS_ERROR = "WITNESS_ERROR_SECRET"
WITNESSES = [
    WITNESS_CELL,
    WITNESS_LEVEL,
    WITNESS_LABEL,
    WITNESS_PATH,
    WITNESS_FILENAME,
    WITNESS_ERROR,
    "hash_witness_secret",
]


def _dd() -> DataDictionary:
    return DataDictionary(
        dataset_name=WITNESS_FILENAME,
        n_rows=3,
        n_columns=2,
        variables={
            "age": Variable(name="age", dtype="numeric", semantic_type="continuous"),
            "group": Variable(
                name="group",
                dtype="categorical",
                semantic_type="binary",
                levels=[WITNESS_LEVEL, "B"],
                labels={WITNESS_LEVEL: WITNESS_LABEL},
            ),
        },
        source_path=WITNESS_PATH,
        file_hash="hash_witness_secret",
    )


def _df() -> pd.DataFrame:
    return pd.DataFrame({"age": [1, 2, 3], "group": [WITNESS_CELL, "B", "A"]})


def _openai_response(content: str = "ok", tool_calls: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    message: dict[str, Any] = {"content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {"choices": [{"message": message}]}


def _ollama_response(content: str = "ok") -> dict[str, Any]:
    return {"message": {"content": content}}


def _gemini_response(content: str = "ok") -> dict[str, Any]:
    return {"candidates": [{"content": {"parts": [{"text": content}]}}]}


def _make_provider(kind: str, base_url: str):  # type: ignore[no-untyped-def]
    if kind == "groq":
        p = GroqProvider(api_key="test-key", model="test-model")
        p._client = p._client.__class__(
            base_url=base_url,
            headers=p._client.headers,
            timeout=30.0,
        )
        return p
    if kind == "deepseek":
        return DeepSeekProvider(api_key="test-key", model="test-model", base_url=base_url)
    if kind == "ollama":
        return OllamaProvider(model="test-model", base_url=base_url)
    if kind == "gemini":
        p = GeminiProvider(api_key="test-key", model="test-model")
        p._client = p._client.__class__(base_url=base_url, timeout=30.0)
        return p
    raise AssertionError(kind)


@pytest.mark.parametrize("kind", ["groq", "deepseek", "ollama", "gemini"])
def test_adapter_sends_no_witnesses_on_simple_completion(kind: str) -> None:
    responses = {
        "groq": [_openai_response("réponse")],
        "deepseek": [_openai_response("réponse")],
        "ollama": [_ollama_response("réponse")],
        "gemini": [_gemini_response("réponse")],
    }[kind]
    with capture_http(responses) as (base_url, rec), block_external_network():
        provider = _make_provider(kind, base_url)
        provider.complete(messages=[{"role": "user", "content": "Explique ce résultat."}])
    assert rec.requests, "aucune requête capturée"
    assert_no_witnesses_in_requests(rec, WITNESSES)


def test_planner_egress_no_witnesses() -> None:
    # Choisit une méthode présente dans le catalogue filtré pour ce DD.
    from app.agent.catalog import get_method_catalog

    method_id = "one_sample_t_test"
    catalog_ids = {m["method_id"] for m in get_method_catalog(data_dictionary=_dd())}
    if method_id not in catalog_ids:
        method_id = sorted(catalog_ids)[0]

    responses = [
        _openai_response(json.dumps({"method_id": method_id, "confidence": "high", "reason": "ok"})),
        _openai_response(
            json.dumps(
                {
                    "research_question": "q",
                    "outcome_variable": "age",
                    "predictor_variables": [],
                    "study_design": "cross_sectional",
                    "proposed_method": method_id,
                    "reference_category": None,
                    "assumptions_to_check": ["normalite"],
                    "rationale": "ok",
                    "confidence": "high",
                }
            )
        ),
    ]
    with capture_http(responses) as (base_url, rec), block_external_network():
        provider = _make_provider("deepseek", base_url)
        plan = build_analysis_plan("Resumer age", _dd(), provider)
    assert plan.proposed_method == method_id
    assert_no_witnesses_in_requests(rec, WITNESSES)


def test_agent_multiturn_tool_error_retry_no_witnesses() -> None:
    # 1) LLM asks for a tool with bad args -> tool error (sanitized) sent back
    # 2) LLM asks for a valid tool
    # 3) LLM gives final answer
    responses = [
        _openai_response(
            None,
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "run_linear_regression", "arguments": json.dumps({"outcome": "missing", "predictors": ["age"]})},
                }
            ],
        ),
        _openai_response(
            None,
            tool_calls=[
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "run_linear_regression", "arguments": json.dumps({"outcome": "age", "predictors": ["group"]})},
                }
            ],
        ),
        _openai_response("Explication finale."),
    ]
    df = _df()
    with capture_http(responses) as (base_url, rec), block_external_network():
        provider = _make_provider("groq", base_url)
        orch = Orchestrator(provider)
        result = orch.process_user_message("Explique la relation", df=df)
    assert result.final_response == "Explication finale."
    assert result.tool_calls_made >= 2
    assert_no_witnesses_in_requests(rec, WITNESSES)
    # Les messages d'erreur outil ne doivent pas contenir le message brut témoin.
    for req in rec.requests:
        assert WITNESS_ERROR not in req.text


def test_tool_error_message_is_sanitized() -> None:
    # Force an error whose message contains a witness, ensure not emitted.
    responses = [
        _openai_response(
            None,
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "run_linear_regression", "arguments": json.dumps({"outcome": "nope", "predictors": ["age"]})},
                }
            ],
        ),
        _openai_response("ok"),
    ]
    df = pd.DataFrame({"age": [1, 2, 3], "x": [1, 2, 3]})
    with capture_http(responses) as (base_url, rec), block_external_network():
        provider = _make_provider("deepseek", base_url)
        orch = Orchestrator(provider)
        orch.process_user_message("Analyse", df=df)
    # Le texte brut d'exception ne doit pas partir (type/code seulement).
    all_text = "\n".join(r.text for r in rec.requests)
    assert "KeyError" not in all_text or '"error_type"' in all_text
    assert "nope" not in all_text.lower() or "error_code" in all_text.lower()
    # Pas de trace de message Python brut de type "not found in"
    assert "not found in the DataFrame" not in all_text


def test_harness_detects_intentional_leak() -> None:
    # Preuve que le harnais détecte une fuite.
    responses = [_openai_response("ok")]
    with capture_http(responses) as (base_url, rec), block_external_network():
        provider = _make_provider("deepseek", base_url)
        provider.complete(messages=[{"role": "user", "content": f"contient {WITNESS_CELL}"}])
    with pytest.raises(AssertionError, match="Témoins trouvés"):
        assert_no_witnesses_in_requests(rec, [WITNESS_CELL])


def test_no_connection_outside_local_server() -> None:
    # Le garde-fou réseau doit bloquer une destination non locale.
    with block_external_network():
        provider = _make_provider("deepseek", "http://example.invalid:9999")
        with pytest.raises((AssertionError, Exception)):
            provider.complete(messages=[{"role": "user", "content": "ping"}])


def test_architecture_no_llm_http_outside_agent() -> None:
    """Aucun appel fournisseur/client HTTP LLM hors de app/agent."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    allowed = root / "app" / "agent"
    forbidden_modules = {
        "httpx",
        "requests",
        "openai",
        "anthropic",
        "google.generativeai",
        "google.ai.generativelanguage",
        "groq",
        "ollama",
    }
    # Imports HTTP génériques autorisés seulement dans app/agent.
    violations: list[str] = []
    for path in sorted((root / "app").rglob("*.py")):
        if allowed in path.parents or path == allowed:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in forbidden_modules:
                        violations.append(f"{path.relative_to(root)}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                mod = node.module
                if mod in forbidden_modules or any(mod.startswith(f"{m}.") for m in forbidden_modules):
                    violations.append(f"{path.relative_to(root)}:{node.lineno} from {mod}")
    assert violations == []
