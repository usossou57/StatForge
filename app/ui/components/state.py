"""Accès centralisé à l'état de session Streamlit (T33.1).

Les modules UI doivent passer par ce module au lieu de toucher
``st.session_state`` directement.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from app.core.context import RuntimeContext

DEFAULTS: dict[str, Any] = {
    "file_uploaded": False,
    "df": None,
    "dataset_name": None,
    "data_dictionary": None,
    "profile": None,
    "chat_history": [],
    "current_plan": None,
    "current_result": None,
    "current_project_id": None,
    "current_dataset_id": None,
    "current_analysis_id": None,
    "dataset_overview": None,
    "uploaded_file_id": None,
    "just_updated_project_id": None,
    "just_updated_count": 0,
    "transform_log": None,
    "undo_stack": [],
    "redo_stack": [],
    "navigate_to": None,
    "research_question": "",
}


def init_state() -> None:
    """Initialise les clés de session manquantes."""
    for key, value in DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value


def get(key: str, default: Any = None) -> Any:
    return st.session_state.get(key, default)


def set_value(key: str, value: Any) -> None:
    st.session_state[key] = value


def update(**values: Any) -> None:
    for key, value in values.items():
        st.session_state[key] = value


def delete(key: str) -> None:
    if key in st.session_state:
        del st.session_state[key]


def reset_session() -> None:
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    init_state()


def runtime_context() -> RuntimeContext:
    return RuntimeContext(
        mode="desktop",
        user_id="local",
        data_root=Path.home() / ".local" / "share" / "statforge",
    )


def current_project_label() -> str:
    project_id = get("current_project_id")
    dataset_name = get("dataset_name")
    if project_id and dataset_name:
        return f"{dataset_name} ({project_id[:8]})"
    if project_id:
        return str(project_id)[:8]
    return "Aucun projet ouvert"


def request_navigation(page_key: str) -> None:
    """Demande une navigation programmatique (consommée par l'entrée)."""
    set_value("navigate_to", page_key)
