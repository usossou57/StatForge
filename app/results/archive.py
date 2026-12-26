"""Reconstruction d'un ``AnalysisResult`` depuis une archive JSON (V3 §7.2).

Le module accepte deux formats d'archive :
- le JSON produit par ``AnalysisResult.to_json()`` ;
- l'ancien JSON V1 produit par ``save_analysis`` (format ``AnalysisProject``),
  auquel cas les champs absents de la V1 prennent des valeurs neutres.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from app.diagnostics.models import DiagnosticFinding, Severity
from app.errors import InvalidMethodInputError
from app.results.models import AnalysisResult


def _as_dict(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return list(value)
    if isinstance(value, tuple):
        return list(value)
    return []


def _as_str_list(value: Any) -> list[str]:
    return [str(item) for item in _as_list(value)]


def _parse_severity(value: Any) -> Severity:
    if isinstance(value, Severity):
        return value
    if isinstance(value, str):
        try:
            return Severity(value)
        except ValueError:
            try:
                return Severity[value.upper()]
            except KeyError:
                return Severity.INFORMATION
    return Severity.INFORMATION


def _parse_created_at(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=UTC)
    if isinstance(value, str) and value:
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            return datetime.now(UTC)
        return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)
    return datetime.now(UTC)


def _parse_diagnostics(value: Any) -> list[DiagnosticFinding]:
    findings: list[DiagnosticFinding] = []
    for item in _as_list(value):
        if isinstance(item, DiagnosticFinding):
            findings.append(item)
            continue
        if isinstance(item, dict):
            details = _as_dict(item.get("details"))
            if "value" in item and "value" not in details:
                details["value"] = item["value"]
            findings.append(
                DiagnosticFinding(
                    code=str(item.get("code", "")),
                    severity=_parse_severity(item.get("severity")),
                    message=str(item.get("message", "")),
                    details=details,
                )
            )
            continue
        findings.append(
            DiagnosticFinding(
                code="",
                severity=Severity.INFORMATION,
                message=str(item),
                details={},
            )
        )
    return findings


def _parse_number_map(value: Any) -> dict[str, Any]:
    return _as_dict(value)


def _parse_confidence_intervals(value: Any) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, interval in _as_dict(value).items():
        if isinstance(interval, (list, tuple)) and len(interval) == 2:
            result[key] = (interval[0], interval[1])
        else:
            result[key] = interval
    return result


def result_from_archive(data: dict[str, Any]) -> AnalysisResult:
    """Reconstruit un ``AnalysisResult`` depuis un dictionnaire d'archive.

    Args:
        data: Dictionnaire issu de ``AnalysisResult.to_json()`` ou d'un ancien
            projet V1 sauvegardé par ``save_analysis``.

    Returns:
        Un ``AnalysisResult`` exploitable par les tableaux de publication V2.

    Raises:
        InvalidMethodInputError: Si l'archive n'est pas un dictionnaire valide
            ou ne contient pas de méthode exploitable.
    """
    if not isinstance(data, dict):
        raise InvalidMethodInputError("Archive d'analyse invalide : objet attendu.")

    method = data.get("method") or data.get("proposed_method")
    if not isinstance(method, str) or not method.strip():
        raise InvalidMethodInputError("Archive d'analyse invalide : méthode absente.")

    dataset_id = data.get("dataset_id")
    if not isinstance(dataset_id, str) or not dataset_id:
        dataset_id = (
            data.get("dataset_hash")
            or data.get("dataset_name")
            or "archive"
        )
        dataset_id = str(dataset_id)

    sample_size_raw = data.get("sample_size")
    if sample_size_raw is None:
        sample_size_raw = data.get("dataset_rows", 0)
    if sample_size_raw is None:
        sample_size_raw = 0
    try:
        sample_size = int(sample_size_raw)
    except (TypeError, ValueError) as exc:
        raise InvalidMethodInputError(
            "Archive d'analyse invalide : taille d'échantillon incorrecte."
        ) from exc

    project_id_raw = data.get("project_id")
    project_id = str(project_id_raw) if isinstance(project_id_raw, str) else None

    model_metrics = _as_dict(data.get("model_metrics"))

    return AnalysisResult(
        method=method,
        dataset_id=dataset_id,
        variables=_as_dict(data.get("variables")),
        sample_size=sample_size,
        preprocessing=_as_str_list(data.get("preprocessing")),
        estimates=_parse_number_map(data.get("estimates")),
        standard_errors=_parse_number_map(data.get("standard_errors")),
        confidence_intervals=_parse_confidence_intervals(
            data.get("confidence_intervals")
        ),
        p_values=_parse_number_map(data.get("p_values")),
        model_metrics=model_metrics,
        diagnostics=_parse_diagnostics(data.get("diagnostics")),
        warnings=_as_str_list(data.get("warnings")),
        assumptions_checked=_as_str_list(data.get("assumptions_checked")),
        generated_code=str(data.get("generated_code") or ""),
        execution_log=_as_str_list(data.get("execution_log")),
        software_versions={
            str(key): str(value)
            for key, value in _as_dict(data.get("software_versions")).items()
        },
        created_at=_parse_created_at(data.get("created_at")),
        project_id=project_id,
    )
