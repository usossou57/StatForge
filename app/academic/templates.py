"""Types de projets académiques et champs proposés (V3 T34.2)."""

from __future__ import annotations

from dataclasses import dataclass

from app.academic.models import DocumentType


@dataclass(frozen=True)
class ProjectTypeTemplate:
    document_type: DocumentType
    label_fr: str
    description_fr: str
    suggested_fields: tuple[str, ...]


PROJECT_TYPE_TEMPLATES: dict[DocumentType, ProjectTypeTemplate] = {
    "analysis": ProjectTypeTemplate(
        document_type="analysis",
        label_fr="Analyse",
        description_fr="Analyse statistique sans cadre académique imposé.",
        suggested_fields=(),
    ),
    "licence_thesis": ProjectTypeTemplate(
        document_type="licence_thesis",
        label_fr="Mémoire de licence",
        description_fr="Travail de fin de cycle licence.",
        suggested_fields=(
            "title",
            "authors",
            "supervisor",
            "institution",
            "faculty",
            "discipline",
            "degree_level",
            "problem_statement",
            "research_questions",
            "objectives",
            "methodology_text",
        ),
    ),
    "master_thesis": ProjectTypeTemplate(
        document_type="master_thesis",
        label_fr="Mémoire de master",
        description_fr="Mémoire de master / DEA.",
        suggested_fields=(
            "title",
            "abstract",
            "keywords",
            "authors",
            "supervisor",
            "institution",
            "faculty",
            "discipline",
            "degree_level",
            "problem_statement",
            "research_questions",
            "objectives",
            "hypotheses",
            "methodology_text",
        ),
    ),
    "phd_thesis": ProjectTypeTemplate(
        document_type="phd_thesis",
        label_fr="Thèse de doctorat",
        description_fr="Thèse doctorale.",
        suggested_fields=(
            "title",
            "abstract",
            "keywords",
            "authors",
            "supervisor",
            "institution",
            "faculty",
            "discipline",
            "degree_level",
            "problem_statement",
            "research_questions",
            "objectives",
            "hypotheses",
            "methodology_text",
        ),
    ),
    "article": ProjectTypeTemplate(
        document_type="article",
        label_fr="Article scientifique",
        description_fr="Article de recherche.",
        suggested_fields=(
            "title",
            "abstract",
            "keywords",
            "authors",
            "institution",
            "discipline",
            "problem_statement",
            "research_questions",
            "objectives",
            "hypotheses",
            "methodology_text",
        ),
    ),
    "study_report": ProjectTypeTemplate(
        document_type="study_report",
        label_fr="Rapport d'étude",
        description_fr="Rapport d'étude ou rapport technique.",
        suggested_fields=(
            "title",
            "abstract",
            "keywords",
            "authors",
            "institution",
            "problem_statement",
            "research_questions",
            "objectives",
            "methodology_text",
        ),
    ),
}


def list_project_types() -> list[ProjectTypeTemplate]:
    """Retourne les types de projet dans l'ordre recommandé."""
    order: list[DocumentType] = [
        "analysis",
        "study_report",
        "article",
        "licence_thesis",
        "master_thesis",
        "phd_thesis",
    ]
    return [PROJECT_TYPE_TEMPLATES[key] for key in order]


def get_project_type_template(document_type: str) -> ProjectTypeTemplate:
    """Retourne le template d'un type de projet."""
    if document_type not in PROJECT_TYPE_TEMPLATES:
        raise KeyError(f"Type de projet inconnu : {document_type!r}")
    return PROJECT_TYPE_TEMPLATES[document_type]  # type: ignore[index]
