"""Helpers UI partagés (T33.1)."""

from __future__ import annotations

from typing import Any

from app.services import analyses as analyses_service
from app.ui.components import state


def load_analysis_entry(entry: dict[str, Any]) -> Any:
    """Charge une analyse archivée et met à jour l'état de session."""
    ctx = state.runtime_context()
    result = analyses_service.load_analysis_result(
        ctx, entry["project_id"], entry["analysis_id"]
    )
    if state.get("current_project_id") != entry["project_id"]:
        state.update(
            df=None,
            file_uploaded=False,
            current_dataset_id=None,
            dataset_overview=None,
            data_dictionary=None,
            uploaded_file_id=None,
        )
    state.update(
        current_project_id=entry["project_id"],
        current_analysis_id=entry["analysis_id"],
        dataset_name=entry.get("dataset_name") or "Inconnu",
        current_result=result,
        research_question=entry.get("research_question") or "",
    )
    return result
