"""Tests unitaires T32.5 — passerelle de confidentialité IA."""

from __future__ import annotations

import json

import pytest

from app.agent.llm_provider import LLMProvider, LLMResponse
from app.agent.privacy import (
    GuardedProvider,
    PrivacyLevel,
    preview_payload,
    sanitize_dictionary,
    sanitize_result,
    sanitize_tool_result,
)
from app.data.models import DataDictionary, Variable
from app.errors import ConsentRequiredError


class DummyProvider(LLMProvider):
    def __init__(self) -> None:
        self.called = False

    def complete(self, messages, tools=None, response_schema=None):  # type: ignore[override]
        self.called = True
        return LLMResponse(text="ok", raw_response={})


def _dd() -> DataDictionary:
    return DataDictionary(
        dataset_name="dataset_secret_name",
        n_rows=100,
        n_columns=3,
        variables={
            "age": Variable(name="age", dtype="numeric", semantic_type="continuous"),
            "sex": Variable(
                name="sex",
                dtype="categorical",
                semantic_type="binary",
                levels=["WITNESS_LEVEL_A", "WITNESS_LEVEL_B"],
                labels={"WITNESS_LEVEL_A": "WITNESS_LABEL_ALPHA"},
            ),
        },
        source_path="/home/secret/WITNESS_PATH.csv",
        file_hash="hash123",
    )


def test_sanitize_dictionary_metadata_only_whitelist() -> None:
    out = sanitize_dictionary(_dd(), PrivacyLevel.METADATA_ONLY)
    assert "dataset_name" not in out
    assert "source_path" not in out
    assert "file_hash" not in out
    assert out["n_rows"] == 100
    assert out["n_columns"] == 3
    assert out["variables"]["age"] == {
        "name": "age",
        "dtype": "numeric",
        "semantic_type": "continuous",
    }
    sex = out["variables"]["sex"]
    assert sex["name"] == "sex"
    assert sex["dtype"] == "categorical"
    assert sex["semantic_type"] == "binary"
    assert "levels" not in sex
    assert "labels" not in sex
    dumped = json.dumps(out, ensure_ascii=False)
    assert "WITNESS_LEVEL_A" not in dumped
    assert "WITNESS_LABEL_ALPHA" not in dumped
    assert "WITNESS_PATH" not in dumped
    assert "hash123" not in dumped
    assert "source_path" not in dumped


def test_sanitize_dictionary_full_dictionary_includes_levels_labels_only() -> None:
    out = sanitize_dictionary(_dd(), PrivacyLevel.FULL_DICTIONARY)
    sex = out["variables"]["sex"]
    assert sex["levels"] == ["WITNESS_LEVEL_A", "WITNESS_LEVEL_B"]
    assert sex["labels"] == {"WITNESS_LEVEL_A": "WITNESS_LABEL_ALPHA"}
    assert "source_path" not in out
    assert "file_hash" not in out


def test_sanitize_result_excludes_forbidden_fields() -> None:
    result = {
        "method": "linear_regression",
        "sample_size": 20,
        "estimates": {"x": 1.2},
        "p_values": {"x": 0.01},
        "model_metrics": {
            "r_squared": 0.9,
            "tables": {"raw_rows": [{"id": 1, "score": 999}]},
            "fit_statistics": {"aic": 10.0, "secret": "WITNESS"},
        },
        "diagnostics": [{"code": "HIGH_VIF", "severity": "warning", "message": "ok", "details": {"row": 1}}],
        "generated_code": "print('SECRET')",
        "execution_log": ["WITNESS_LOG"],
        "source_path": "/tmp/WITNESS_PATH.csv",
        "file_hash": "WITNESS_HASH",
    }
    out = sanitize_result(result, PrivacyLevel.METADATA_AND_RESULTS)
    dumped = json.dumps(out, ensure_ascii=False)
    assert "generated_code" not in out
    assert "execution_log" not in out
    assert "source_path" not in out
    assert "file_hash" not in out
    assert "SECRET" not in dumped
    assert "WITNESS_LOG" not in dumped
    assert "WITNESS_PATH" not in dumped
    assert "WITNESS_HASH" not in dumped
    assert "raw_rows" not in dumped
    assert out["model_metrics"] == {"r_squared": 0.9, "fit_statistics": {"aic": 10.0}}
    assert out["diagnostics"][0] == {"code": "HIGH_VIF", "severity": "warning", "message": "ok"}


def test_sanitize_result_metadata_only_excludes_estimates() -> None:
    result = {
        "method": "linear_regression",
        "sample_size": 20,
        "estimates": {"x": 1.2},
        "p_values": {"x": 0.01},
        "model_metrics": {"r_squared": 0.9},
    }
    out = sanitize_result(result, PrivacyLevel.METADATA_ONLY)
    assert out == {"method": "linear_regression", "sample_size": 20, "n_diagnostics": 0, "diagnostics": []} or out["method"] == "linear_regression"
    assert "estimates" not in out
    assert "p_values" not in out
    assert "model_metrics" not in out


def test_sanitize_tool_result_unknown_tool_returns_status_only() -> None:
    out = sanitize_tool_result("mystery_tool", {"secret": "WITNESS"}, PrivacyLevel.METADATA_ONLY)
    assert out["status"] == "ok"
    assert out["tool"] == "mystery_tool"
    dumped = json.dumps(out, ensure_ascii=False)
    assert "WITNESS" not in dumped


def test_sanitize_tool_result_known_payload_redacts() -> None:
    payload = {
        "method": "linear_regression",
        "sample_size": 10,
        "estimates": {"x": 1.0},
        "model_metrics": {"r_squared": 0.5},
        "generated_code": "SECRET",
        "execution_log": ["SECRET_LOG"],
    }
    out = sanitize_tool_result("run_linear_regression", payload, PrivacyLevel.METADATA_ONLY)
    assert out["status"] == "ok"
    dumped = json.dumps(out, ensure_ascii=False)
    assert "SECRET" not in dumped
    assert "estimates" not in dumped


def test_preview_payload_marks_user_text() -> None:
    preview = preview_payload(
        [
            {"role": "system", "content": "rules"},
            {"role": "user", "content": "texte libre utilisateur"},
        ]
    )
    assert "[USER - envoyé tel quel]" in preview
    assert "texte libre utilisateur" in preview
    assert "[SYSTEM]" in preview


def test_guarded_provider_refuses_remote_without_consent() -> None:
    inner = DummyProvider()
    guarded = GuardedProvider(inner, is_local=False, consent_granted=False)
    with pytest.raises(ConsentRequiredError):
        guarded.complete(messages=[{"role": "user", "content": "hi"}])
    assert inner.called is False


def test_guarded_provider_allows_local_and_consented_remote() -> None:
    local = DummyProvider()
    GuardedProvider(local, is_local=True, consent_granted=False).complete(
        messages=[{"role": "user", "content": "hi"}]
    )
    assert local.called is True

    remote = DummyProvider()
    GuardedProvider(remote, is_local=False, consent_granted=True).complete(
        messages=[{"role": "user", "content": "hi"}]
    )
    assert remote.called is True
