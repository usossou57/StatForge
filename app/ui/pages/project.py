"""Page Projet (T33.1)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.services import analyses as analyses_service
from app.ui.components import state
from app.ui.components.helpers import load_analysis_entry


def render() -> None:
    state.init_state()
    st.title("🗂️ Projet")
    st.markdown("Liste des analyses sauvegardées (projets) et réouverture.")

    ctx = state.runtime_context()
    analyses = analyses_service.list_all_analyses(ctx)
    if not analyses:
        st.info("Aucun projet sauvegardé pour le moment.")
    else:
        display_rows = [
            {
                "analysis_id": entry["analysis_id"],
                "project_id": entry["project_id"],
                "project_name": entry.get("project_name", ""),
                "created_at": entry.get("created_at"),
                "dataset_name": entry.get("dataset_name"),
                "method": entry.get("method"),
                "research_question": entry.get("research_question"),
            }
            for entry in analyses
        ]
        st.dataframe(pd.DataFrame(display_rows), use_container_width=True)
        ids = [entry["analysis_id"] for entry in analyses]
        selected = st.selectbox(
            "Ouvrir une analyse sauvegardée",
            ids,
            key="project_open_select",
        )

        selected_meta = next(
            (entry for entry in analyses if entry["analysis_id"] == selected),
            None,
        )

        def _load(selected_open: bool) -> None:
            if selected_meta is None:
                st.error("Projet introuvable.")
                return
            try:
                result = load_analysis_entry(selected_meta)
            except Exception as exc:
                st.error(f"Erreur lors du chargement : {exc}")
                return
            msg = f"Projet chargé : {selected_meta['analysis_id']} ({result.method})."
            if selected_open:
                state.request_navigation("results")
                st.success(msg)
                st.rerun()
            else:
                st.success(msg + " Rendez-vous sur la page Résultats pour voir le résultat.")

        col_load, col_open = st.columns(2)
        with col_load:
            if st.button("📂 Charger", key="project_load_btn"):
                _load(False)
        with col_open:
            if st.button("📂 Charger et ouvrir", key="project_load_open_btn"):
                _load(True)

    st.markdown("---")
    st.caption(
        "La sauvegarde automatique du projet courant est effectuée après chaque analyse exécutée."
    )


if __name__ == "__main__":
    render()
