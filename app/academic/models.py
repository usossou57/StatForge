"""Modèles du projet académique (V3, spec §7.3)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

from app.errors import SchemaVersionError, StorageError

ACADEMIC_SCHEMA_VERSION = 1

DocumentType = Literal[
    "analysis",
    "licence_thesis",
    "master_thesis",
    "phd_thesis",
    "article",
    "study_report",
]

ALLOWED_DOCUMENT_TYPES = {
    "analysis",
    "licence_thesis",
    "master_thesis",
    "phd_thesis",
    "article",
    "study_report",
}

ALLOWED_OBJECTIVE_KINDS = {"general", "specific"}
ALLOWED_HYPOTHESIS_ASSESSMENTS = {
    "not_assessed",
    "supported",
    "not_supported",
    "inconclusive",
}
ALLOWED_INTERPRETATION_KINDS = {
    "observed",
    "statistical",
    "scientific",
    "limitation",
}
ALLOWED_INTERPRETATION_ORIGINS = {"user", "ai_draft"}


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _require_str(value: Any, label: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise StorageError(f"{label} invalide : chaîne attendue.")
    if not allow_empty and not value.strip():
        raise StorageError(f"{label} invalide : valeur vide.")
    return value


def _optional_str(value: Any, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise StorageError(f"{label} invalide : chaîne ou null attendu.")
    return value


def _require_bool(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise StorageError(f"{label} invalide : booléen attendu.")
    return value


def _require_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise StorageError(f"{label} invalide : entier attendu.")
    return value


def _require_str_list(value: Any, label: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise StorageError(f"{label} invalide : liste de chaînes attendue.")
    return list(value)


def _parse_datetime(value: Any, label: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise StorageError(f"{label} invalide : date ISO attendue.")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise StorageError(f"{label} invalide : date ISO attendue.") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed


def _dt_to_iso(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.isoformat()


@dataclass
class ResearchObjective:
    objective_id: str
    text: str
    kind: Literal["general", "specific"]
    parent_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ResearchObjective":
        if not isinstance(data, dict):
            raise StorageError("Objectif invalide : objet attendu.")
        kind = _require_str(data.get("kind"), "kind d'objectif")
        if kind not in ALLOWED_OBJECTIVE_KINDS:
            raise StorageError("kind d'objectif invalide.")
        return cls(
            objective_id=_require_str(data.get("objective_id"), "objective_id"),
            text=_require_str(data.get("text"), "text d'objectif", allow_empty=True),
            kind=kind,  # type: ignore[arg-type]
            parent_id=_optional_str(data.get("parent_id"), "parent_id"),
        )


@dataclass
class Hypothesis:
    hypothesis_id: str
    text: str
    objective_id: str | None = None
    # Jugement de l'utilisateur uniquement, jamais déduit d'une p-value ni d'une IA.
    user_assessment: Literal[
        "not_assessed", "supported", "not_supported", "inconclusive"
    ] = "not_assessed"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Hypothesis":
        if not isinstance(data, dict):
            raise StorageError("Hypothèse invalide : objet attendu.")
        assessment = data.get("user_assessment", "not_assessed")
        assessment = _require_str(assessment, "user_assessment")
        if assessment not in ALLOWED_HYPOTHESIS_ASSESSMENTS:
            raise StorageError("user_assessment invalide.")
        return cls(
            hypothesis_id=_require_str(data.get("hypothesis_id"), "hypothesis_id"),
            text=_require_str(data.get("text"), "text d'hypothèse", allow_empty=True),
            objective_id=_optional_str(data.get("objective_id"), "objective_id"),
            user_assessment=assessment,  # type: ignore[arg-type]
        )


@dataclass
class Interpretation:
    interpretation_id: str
    analysis_id: str
    kind: Literal["observed", "statistical", "scientific", "limitation"]
    text: str
    origin: Literal["user", "ai_draft"]
    validated_by_user: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Interpretation":
        if not isinstance(data, dict):
            raise StorageError("Interprétation invalide : objet attendu.")
        kind = _require_str(data.get("kind"), "kind d'interprétation")
        if kind not in ALLOWED_INTERPRETATION_KINDS:
            raise StorageError("kind d'interprétation invalide.")
        origin = _require_str(data.get("origin"), "origin d'interprétation")
        if origin not in ALLOWED_INTERPRETATION_ORIGINS:
            raise StorageError("origin d'interprétation invalide.")
        return cls(
            interpretation_id=_require_str(
                data.get("interpretation_id"), "interpretation_id"
            ),
            analysis_id=_require_str(data.get("analysis_id"), "analysis_id"),
            kind=kind,  # type: ignore[arg-type]
            text=_require_str(data.get("text"), "text d'interprétation", allow_empty=True),
            origin=origin,  # type: ignore[arg-type]
            validated_by_user=_require_bool(
                data.get("validated_by_user", False), "validated_by_user"
            ),
        )


@dataclass
class AnalysisLink:
    analysis_id: str
    objective_ids: list[str] = field(default_factory=list)
    hypothesis_ids: list[str] = field(default_factory=list)
    title: str | None = None
    included_in_report: bool = True
    order: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AnalysisLink":
        if not isinstance(data, dict):
            raise StorageError("Lien d'analyse invalide : objet attendu.")
        return cls(
            analysis_id=_require_str(data.get("analysis_id"), "analysis_id"),
            objective_ids=_require_str_list(
                data.get("objective_ids", []), "objective_ids"
            ),
            hypothesis_ids=_require_str_list(
                data.get("hypothesis_ids", []), "hypothesis_ids"
            ),
            title=_optional_str(data.get("title"), "title"),
            included_in_report=_require_bool(
                data.get("included_in_report", True), "included_in_report"
            ),
            order=_require_int(data.get("order", 0), "order"),
        )


@dataclass
class AcademicProject:
    project_id: str
    title: str
    document_type: DocumentType
    abstract: str = ""
    keywords: list[str] = field(default_factory=list)
    authors: list[str] = field(default_factory=list)
    supervisor: str | None = None
    institution: str | None = None
    faculty: str | None = None
    discipline: str | None = None
    degree_level: str | None = None
    problem_statement: str = ""
    research_questions: list[str] = field(default_factory=list)
    objectives: list[ResearchObjective] = field(default_factory=list)
    hypotheses: list[Hypothesis] = field(default_factory=list)
    methodology_text: str = ""
    analyses: list[AnalysisLink] = field(default_factory=list)
    interpretations: list[Interpretation] = field(default_factory=list)
    profile_id: str | None = None
    template_id: str | None = None
    allow_remote_ai: bool = False
    privacy_level: str = "metadata_only"
    schema_version: int = ACADEMIC_SCHEMA_VERSION
    created_at: datetime = field(default_factory=_utc_now)
    updated_at: datetime = field(default_factory=_utc_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "project_id": self.project_id,
            "title": self.title,
            "document_type": self.document_type,
            "abstract": self.abstract,
            "keywords": list(self.keywords),
            "authors": list(self.authors),
            "supervisor": self.supervisor,
            "institution": self.institution,
            "faculty": self.faculty,
            "discipline": self.discipline,
            "degree_level": self.degree_level,
            "problem_statement": self.problem_statement,
            "research_questions": list(self.research_questions),
            "objectives": [o.to_dict() for o in self.objectives],
            "hypotheses": [h.to_dict() for h in self.hypotheses],
            "methodology_text": self.methodology_text,
            "analyses": [a.to_dict() for a in self.analyses],
            "interpretations": [i.to_dict() for i in self.interpretations],
            "profile_id": self.profile_id,
            "template_id": self.template_id,
            "allow_remote_ai": self.allow_remote_ai,
            "privacy_level": self.privacy_level,
            "created_at": _dt_to_iso(self.created_at),
            "updated_at": _dt_to_iso(self.updated_at),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AcademicProject":
        if not isinstance(data, dict):
            raise StorageError("Projet académique invalide : objet JSON attendu.")
        version = data.get("schema_version")
        if isinstance(version, bool) or not isinstance(version, int):
            raise SchemaVersionError(
                "Champ schema_version absent ou invalide dans academic.json."
            )
        if version != ACADEMIC_SCHEMA_VERSION:
            raise SchemaVersionError(
                f"Version de schéma {version} non supportée "
                f"(version attendue : {ACADEMIC_SCHEMA_VERSION})."
            )

        document_type = _require_str(data.get("document_type"), "document_type")
        if document_type not in ALLOWED_DOCUMENT_TYPES:
            raise StorageError("document_type invalide.")

        project = cls(
            project_id=_require_str(data.get("project_id"), "project_id"),
            title=_require_str(data.get("title"), "title", allow_empty=True),
            document_type=document_type,  # type: ignore[arg-type]
            abstract=_require_str(data.get("abstract", ""), "abstract", allow_empty=True),
            keywords=_require_str_list(data.get("keywords", []), "keywords"),
            authors=_require_str_list(data.get("authors", []), "authors"),
            supervisor=_optional_str(data.get("supervisor"), "supervisor"),
            institution=_optional_str(data.get("institution"), "institution"),
            faculty=_optional_str(data.get("faculty"), "faculty"),
            discipline=_optional_str(data.get("discipline"), "discipline"),
            degree_level=_optional_str(data.get("degree_level"), "degree_level"),
            problem_statement=_require_str(
                data.get("problem_statement", ""), "problem_statement", allow_empty=True
            ),
            research_questions=_require_str_list(
                data.get("research_questions", []), "research_questions"
            ),
            objectives=[
                ResearchObjective.from_dict(item)
                for item in _require_list(data.get("objectives", []), "objectives")
            ],
            hypotheses=[
                Hypothesis.from_dict(item)
                for item in _require_list(data.get("hypotheses", []), "hypotheses")
            ],
            methodology_text=_require_str(
                data.get("methodology_text", ""), "methodology_text", allow_empty=True
            ),
            analyses=[
                AnalysisLink.from_dict(item)
                for item in _require_list(data.get("analyses", []), "analyses")
            ],
            interpretations=[
                Interpretation.from_dict(item)
                for item in _require_list(data.get("interpretations", []), "interpretations")
            ],
            profile_id=_optional_str(data.get("profile_id"), "profile_id"),
            template_id=_optional_str(data.get("template_id"), "template_id"),
            allow_remote_ai=_require_bool(
                data.get("allow_remote_ai", False), "allow_remote_ai"
            ),
            privacy_level=_require_str(
                data.get("privacy_level", "metadata_only"), "privacy_level"
            ),
            schema_version=version,
            created_at=_parse_datetime(data.get("created_at"), "created_at"),
            updated_at=_parse_datetime(data.get("updated_at"), "updated_at"),
        )
        project.validate_links()
        return project

    @classmethod
    def from_json(cls, json_str: str) -> "AcademicProject":
        if not isinstance(json_str, str):
            raise StorageError("Contenu academic.json invalide : chaîne attendue.")
        try:
            data = json.loads(json_str)
        except json.JSONDecodeError as exc:
            raise StorageError("Fichier academic.json invalide ou illisible.") from exc
        return cls.from_dict(data)

    def validate_links(self) -> None:
        """Valide les liens internes (identifiants uniques et références connues)."""
        objective_ids = [o.objective_id for o in self.objectives]
        if len(set(objective_ids)) != len(objective_ids):
            raise StorageError("Identifiants d'objectifs dupliqués.")
        hypothesis_ids = [h.hypothesis_id for h in self.hypotheses]
        if len(set(hypothesis_ids)) != len(hypothesis_ids):
            raise StorageError("Identifiants d'hypothèses dupliqués.")
        interpretation_ids = [i.interpretation_id for i in self.interpretations]
        if len(set(interpretation_ids)) != len(interpretation_ids):
            raise StorageError("Identifiants d'interprétations dupliqués.")
        analysis_ids = [a.analysis_id for a in self.analyses]
        if len(set(analysis_ids)) != len(analysis_ids):
            raise StorageError("Identifiants d'analyses dupliqués.")

        objective_id_set = set(objective_ids)
        hypothesis_id_set = set(hypothesis_ids)
        analysis_id_set = set(analysis_ids)

        for hypothesis in self.hypotheses:
            if hypothesis.objective_id and hypothesis.objective_id not in objective_id_set:
                raise StorageError(
                    f"Lien orphelin : l'hypothèse {hypothesis.hypothesis_id!r} "
                    f"référence un objectif inconnu ({hypothesis.objective_id!r})."
                )

        for link in self.analyses:
            for objective_id in link.objective_ids:
                if objective_id not in objective_id_set:
                    raise StorageError(
                        f"Lien orphelin : l'analyse {link.analysis_id!r} "
                        f"référence un objectif inconnu ({objective_id!r})."
                    )
            for hypothesis_id in link.hypothesis_ids:
                if hypothesis_id not in hypothesis_id_set:
                    raise StorageError(
                        f"Lien orphelin : l'analyse {link.analysis_id!r} "
                        f"référence une hypothèse inconnue ({hypothesis_id!r})."
                    )

        for interpretation in self.interpretations:
            if interpretation.analysis_id not in analysis_id_set:
                raise StorageError(
                    f"Lien orphelin : l'interprétation {interpretation.interpretation_id!r} "
                    f"référence une analyse inconnue ({interpretation.analysis_id!r})."
                )


def _require_list(value: Any, label: str) -> list[Any]:
    if not isinstance(value, list):
        raise StorageError(f"{label} invalide : liste attendue.")
    return value
