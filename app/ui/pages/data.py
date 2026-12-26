"""Page Données (T33.1) — import, dictionnaire, édition, journal."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.services import data as data_service
from app.services import projects as projects_service
from app.ui.components import state


def _render_import() -> None:
    st.markdown(
        "Importez votre fichier de données (CSV, Excel, SPSS) pour générer "
        "automatiquement un dictionnaire de données structuré."
    )

    uploaded_file = st.file_uploader(
        "Choisissez un fichier",
        type=["csv", "xlsx", "xls", "sav"],
        help="Formats supportés : CSV, Excel (XLSX/XLS), SPSS (SAV)",
    )

    ctx = state.runtime_context()
    if uploaded_file is not None:
        upload_identity = getattr(uploaded_file, "file_id", None) or (
            uploaded_file.name,
            getattr(uploaded_file, "size", None),
        )
        if upload_identity != state.get("uploaded_file_id"):
            project_id_created: str | None = None
            try:
                project_id_created = projects_service.create_project(
                    ctx, uploaded_file.name
                )
                metadata = data_service.import_dataset_bytes(
                    ctx,
                    project_id_created,
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                )
                dataset_id = metadata["dataset_id"]
                overview = data_service.get_dataset_overview(
                    ctx, project_id_created, dataset_id
                )
                df = data_service.load_dataset(ctx, project_id_created, dataset_id)
                state.update(
                    df=df,
                    dataset_name=uploaded_file.name,
                    file_uploaded=True,
                    current_project_id=project_id_created,
                    current_dataset_id=dataset_id,
                    current_analysis_id=None,
                    dataset_overview=overview,
                    uploaded_file_id=upload_identity,
                    data_dictionary=None,
                    profile=None,
                    chat_history=[],
                    current_plan=None,
                    current_result=None,
                )
                st.success(
                    f"✅ Fichier chargé avec succès : {overview['rows']} lignes, {overview['columns']} colonnes"
                )
            except Exception as e:
                if project_id_created is not None:
                    try:
                        projects_service.delete_project(
                            ctx, project_id_created, confirm=True
                        )
                    except Exception:
                        pass
                st.error(f"❌ Erreur lors de la lecture du fichier : {e}")
                st.exception(e)
                st.stop()

    if not state.get("file_uploaded", False):
        st.info("👆 Uploadez un fichier pour commencer.")
        st.markdown("---")
        st.subheader("📋 Structure attendue")
        st.markdown(
            """
        Votre fichier doit contenir :
        - **Variables numériques** : âge, revenu, score, etc.
        - **Variables catégorielles** : genre, groupe, traitement, etc.
        - **Variable cible (outcome)** : la variable à expliquer/prédire
        """
        )
        return

    df = state.get("df")
    if df is None:
        st.error("❌ Données non disponibles. Veuillez re-uploader votre fichier.")
        st.stop()

    overview_state = state.get("dataset_overview")
    if not isinstance(overview_state, dict):
        project_id = state.get("current_project_id")
        dataset_id = state.get("current_dataset_id")
        if project_id and dataset_id:
            try:
                overview_state = data_service.get_dataset_overview(
                    ctx, project_id, dataset_id
                )
                state.set_value("dataset_overview", overview_state)
            except Exception as e:
                st.error(f"❌ Erreur lors de la génération du dictionnaire : {e}")
                st.exception(e)
                st.stop()
        else:
            st.error("❌ Données non disponibles. Veuillez re-uploader votre fichier.")
            st.stop()
    overview = overview_state

    state.set_value("data_dictionary", overview["dictionary"])
    state.set_value("profile", overview["profile"])
    data_dictionary = overview["dictionary"]

    st.subheader("👁️ Aperçu des données")
    st.dataframe(overview["preview"], use_container_width=True)
    st.markdown(f"*Affichage des 10 premières lignes sur {overview['rows']}.*")

    st.subheader("Dictionnaire de données")
    st.markdown(
        "Le dictionnaire de données est généré automatiquement à partir "
        "de la structure du fichier. Il sera utilisé par l'agent LLM "
        "pour proposer des analyses (sans jamais envoyer les données brutes)."
    )

    st.markdown(f"**Dataset :** {data_dictionary.dataset_name}")
    st.markdown(
        f"**Taille :** {data_dictionary.n_rows} lignes × {data_dictionary.n_columns} colonnes"
    )
    st.markdown(f"**Hash :** `{data_dictionary.file_hash[:12]}...`")
    st.markdown("---")

    st.markdown("### Variables détectées")
    st.dataframe(pd.DataFrame(overview["variables_table"]), use_container_width=True)

    st.subheader("📊 Statistiques descriptives")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Variables numériques**")
        if overview["numeric_describe"] is not None:
            st.dataframe(overview["numeric_describe"], use_container_width=True)
        else:
            st.info("Aucune variable numérique détectée.")
    with col2:
        st.markdown("**Variables catégorielles**")
        categorical_summaries = overview["categorical_summaries"]
        if categorical_summaries:
            for summary in categorical_summaries:
                st.markdown(
                    f"**{summary['var']}** : {summary['n_unique']} modalités uniques"
                )
                st.text(summary["top_values"])
                st.markdown("---")
        else:
            st.info("Aucune variable catégorielle détectée.")


def _render_editor() -> None:
    st.markdown("Éditez les données, suivez le journal des transformations et annulez/rétablissez.")

    if state.get("df") is None:
        if state.get("current_result") is not None:
            st.info(
                "ℹ️ Une analyse est chargée, mais les données brutes ne sont pas stockées dans le projet. "
                "Rechargez le fichier source dans 'Upload & Dictionnaire' pour accéder à l'édition des données."
            )
        else:
            st.warning("⚠️ Veuillez d'abord uploader un fichier dans l'onglet 'Import & dictionnaire'.")
        return

    ctx = state.runtime_context()
    project_id = state.get("current_project_id")
    dataset_id = state.get("current_dataset_id")
    if not project_id or not dataset_id:
        st.error("❌ Données non disponibles. Veuillez re-uploader votre fichier.")
        return

    try:
        view = data_service.get_dataset_edit_view(ctx, project_id, dataset_id)
    except Exception as e:
        st.error(f"❌ Impossible de charger les données : {e}")
        st.exception(e)
        return

    editor_df = pd.DataFrame(view["df"])
    st.subheader("Éditeur de données")
    edited_df = st.data_editor(
        editor_df,
        num_rows="dynamic",
        use_container_width=True,
        key="data_editor_main",
    )
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        if st.button("✅ Appliquer les modifications", type="primary"):
            try:
                updated_df, step = data_service.apply_manual_edit(
                    ctx, project_id, dataset_id, edited_df
                )
                if step is None:
                    st.info("Aucune modification détectée.")
                else:
                    state.update(df=updated_df, dataset_overview=None)
                    st.success(f"Modification appliquée ({step.step_id}).")
                    st.rerun()
            except Exception as e:
                st.error(f"❌ Impossible d'appliquer les modifications : {e}")
                st.exception(e)
    with col_b:
        if st.button("↩️ Annuler", disabled=not view["can_undo"]):
            try:
                restored = data_service.undo_dataset_edit(ctx, project_id, dataset_id)
                if restored is not None:
                    state.update(df=restored, dataset_overview=None)
                    st.rerun()
            except Exception as e:
                st.error(f"❌ Impossible d'annuler la modification : {e}")
                st.exception(e)
    with col_c:
        if st.button("↪️ Rétablir", disabled=not view["can_redo"]):
            try:
                restored = data_service.redo_dataset_edit(ctx, project_id, dataset_id)
                if restored is not None:
                    state.update(df=restored, dataset_overview=None)
                    st.rerun()
            except Exception as e:
                st.error(f"❌ Impossible de rétablir la modification : {e}")
                st.exception(e)

    st.subheader("Journal des transformations")
    if view["has_steps"]:
        st.dataframe(pd.DataFrame(view["log_rows"]), use_container_width=True)
        with st.expander("Voir le script Python reproductible"):
            st.code(view["script"], language="python")
    else:
        st.info("Aucune transformation enregistrée pour le moment.")


def render() -> None:
    state.init_state()
    st.title("🧮 Données")
    tab_import, tab_edit = st.tabs(["Import & dictionnaire", "Édition & journal"])
    with tab_import:
        _render_import()
    with tab_edit:
        _render_editor()


if __name__ == "__main__":
    render()
