"""Page Accueil (T33.1/T33.2 minimal)."""

from __future__ import annotations

import streamlit as st

from app.services import analyses as analyses_service
from app.services import projects as projects_service
from app.ui.components import state
from app.ui.components.helpers import load_analysis_entry


def render() -> None:
    state.init_state()
    st.title("🏠 Accueil")
    st.markdown(
        "Bienvenue dans StatForge. Créez ou ouvrez un projet, puis importez des "
        "données pour démarrer une analyse."
    )

    ctx = state.runtime_context()
    projects = projects_service.list_projects(ctx)
    analyses = analyses_service.list_all_analyses(ctx)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Projets récents")
        if not projects:
            st.info(
                "Aucun projet pour le moment. Créez un projet ou importez un fichier "
                "depuis la page Données."
            )
        else:
            for project in projects[:8]:
                name = project.get("name") or "Projet sans nom"
                created = project.get("created_at") or ""
                label = f"{name} — {created}" if created else name
                if st.button(label, key=f"home_project_{project['project_id']}"):
                    state.update(
                        current_project_id=project["project_id"],
                        current_dataset_id=None,
                        dataset_name=project.get("name"),
                        file_uploaded=False,
                        df=None,
                        dataset_overview=None,
                        data_dictionary=None,
                        current_result=None,
                        current_analysis_id=None,
                    )
                    state.request_navigation("project")
                    st.rerun()
    with col2:
        st.subheader("Dernières analyses")
        if not analyses:
            st.info("Aucune analyse sauvegardée pour le moment.")
        else:
            for entry in analyses[:8]:
                label = (
                    f"{entry.get('method', 'analyse')} — "
                    f"{entry.get('dataset_name') or entry.get('project_name') or 'dataset'}"
                )
                if st.button(label, key=f"home_analysis_{entry['analysis_id']}"):
                    try:
                        load_analysis_entry(entry)
                        state.request_navigation("results")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Erreur lors du chargement : {exc}")

    st.markdown("---")
    st.subheader("Démarrer")
    a, b, c = st.columns(3)
    with a:
        with st.form("home_create_project"):
            new_name = st.text_input("Nom du nouveau projet", placeholder="Mon étude")
            type_options = projects_service.get_project_type_options()
            type_labels = {t["document_type"]: f"{t['label_fr']} — {t['description_fr']}" for t in type_options}
            document_type = st.selectbox(
                "Type de projet",
                options=list(type_labels.keys()),
                format_func=lambda k: type_labels.get(k, k),
                key="home_project_type",
            )
            st.caption("Le type « Analyse » n'impose aucun champ académique obligatoire.")
            submitted = st.form_submit_button("➕ Créer un projet")
        if submitted:
            name = new_name.strip() or "Nouveau projet"
            try:
                project_id = projects_service.create_project(ctx, name, document_type=document_type)
                state.update(
                    current_project_id=project_id,
                    current_dataset_id=None,
                    dataset_name=name,
                    file_uploaded=False,
                    df=None,
                    dataset_overview=None,
                    data_dictionary=None,
                    current_result=None,
                    current_analysis_id=None,
                )
                st.success(f"Projet créé : {name}")
                state.request_navigation("data")
                st.rerun()
            except Exception as exc:
                st.error(f"Impossible de créer le projet : {exc}")
    with b:
        if st.button("📁 Importer des données", type="primary"):
            state.request_navigation("data")
            st.rerun()
    with c:
        if st.button("🗂️ Ouvrir un projet"):
            state.request_navigation("project")
            st.rerun()


if __name__ == "__main__":
    render()
