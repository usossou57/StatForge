"""Page Projet académique (T34.4)."""

from __future__ import annotations

import uuid

import pandas as pd
import streamlit as st

from app.services import analyses as analyses_service
from app.services import projects as projects_service
from app.ui.components import state


KINDS = ["observed", "statistical", "scientific", "limitation"]
KIND_LABELS = {
    "observed": "Observation",
    "statistical": "Statistique",
    "scientific": "Scientifique",
    "limitation": "Limite",
}
ASSESSMENTS = ["not_assessed", "supported", "not_supported", "inconclusive"]
ASSESSMENT_LABELS = {
    "not_assessed": "Non évaluée",
    "supported": "Soutenue",
    "not_supported": "Non soutenue",
    "inconclusive": "Non concluante",
}


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def _get_project_id(ctx) -> str | None:
    pid = state.get("current_project_id")
    projects = projects_service.list_projects(ctx)
    if not projects:
        st.info("Aucun projet. Créez-en un depuis l'Accueil.")
        return None
    ids = [p["project_id"] for p in projects]
    labels = {p["project_id"]: f"{p.get('name', '')} ({p['project_id'][:8]})" for p in projects}
    default_idx = ids.index(pid) if pid in ids else 0
    selected = st.selectbox(
        "Projet actif",
        ids,
        index=default_idx,
        format_func=lambda x: labels.get(x, x),
        key="project_page_project_select",
    )
    if selected != pid:
        state.set_value("current_project_id", selected)
        st.rerun()
    return selected


def _render_objectives(ctx, project_id: str, project: dict) -> None:
    st.subheader("Objectifs")
    objectives = project.get("objectives", [])
    if objectives:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "id": o["objective_id"],
                        "type": o["kind"],
                        "texte": o["text"],
                        "parent_id": o.get("parent_id"),
                    }
                    for o in objectives
                ]
            ),
            use_container_width=True,
        )
    with st.form("add_objective_form", clear_on_submit=True):
        text = st.text_input("Nouvel objectif")
        kind = st.selectbox("Type", ["general", "specific"], format_func=lambda x: "Général" if x == "general" else "Spécifique")
        parent = st.selectbox("Parent (optionnel)", [""] + [o["objective_id"] for o in objectives])
        submitted = st.form_submit_button("Ajouter l'objectif")
    if submitted and text.strip():
        projects_service.add_objective(
            ctx, project_id, objective_id=_new_id("obj"), text=text.strip(), kind=kind, parent_id=parent or None
        )
        st.rerun()

    if objectives:
        oid = st.selectbox("Objectif à modifier/supprimer", [o["objective_id"] for o in objectives], key="obj_edit_select")
        current = next(o for o in objectives if o["objective_id"] == oid)
        new_text = st.text_input("Texte objectif", value=current["text"], key="obj_edit_text")
        c1, c2 = st.columns(2)
        if c1.button("Enregistrer objectif", key="obj_save"):
            projects_service.update_objective(ctx, project_id, oid, text=new_text)
            st.rerun()
        if c2.button("Supprimer objectif", key="obj_delete"):
            projects_service.delete_objective(ctx, project_id, oid)
            st.rerun()


def _render_hypotheses(ctx, project_id: str, project: dict) -> None:
    st.subheader("Hypothèses")
    hypotheses = project.get("hypotheses", [])
    objectives = project.get("objectives", [])
    if hypotheses:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "id": h["hypothesis_id"],
                        "texte": h["text"],
                        "objective_id": h.get("objective_id"),
                        "jugement_utilisateur": ASSESSMENT_LABELS.get(h.get("user_assessment", "not_assessed"), h.get("user_assessment")),
                    }
                    for h in hypotheses
                ]
            ),
            use_container_width=True,
        )
    with st.form("add_hypothesis_form", clear_on_submit=True):
        text = st.text_input("Nouvelle hypothèse")
        objective_id = st.selectbox("Objectif lié (optionnel)", [""] + [o["objective_id"] for o in objectives], key="hyp_obj")
        assessment = st.selectbox("Jugement utilisateur", ASSESSMENTS, format_func=lambda x: ASSESSMENT_LABELS[x], key="hyp_assess_new")
        submitted = st.form_submit_button("Ajouter l'hypothèse")
    if submitted and text.strip():
        projects_service.add_hypothesis(
            ctx,
            project_id,
            hypothesis_id=_new_id("hyp"),
            text=text.strip(),
            objective_id=objective_id or None,
            user_assessment=assessment,
        )
        st.rerun()

    if hypotheses:
        hid = st.selectbox("Hypothèse à modifier/supprimer", [h["hypothesis_id"] for h in hypotheses], key="hyp_edit_select")
        current = next(h for h in hypotheses if h["hypothesis_id"] == hid)
        new_text = st.text_input("Texte hypothèse", value=current["text"], key="hyp_edit_text")
        new_assessment = st.selectbox(
            "Jugement utilisateur (modifié par l'utilisateur uniquement)",
            ASSESSMENTS,
            index=ASSESSMENTS.index(current.get("user_assessment", "not_assessed")),
            format_func=lambda x: ASSESSMENT_LABELS[x],
            key="hyp_edit_assess",
        )
        c1, c2 = st.columns(2)
        if c1.button("Enregistrer hypothèse", key="hyp_save"):
            projects_service.update_hypothesis(ctx, project_id, hid, text=new_text, user_assessment=new_assessment)
            st.rerun()
        if c2.button("Supprimer hypothèse", key="hyp_delete"):
            projects_service.delete_hypothesis(ctx, project_id, hid)
            st.rerun()


def _render_interpretations(ctx, project_id: str, project: dict) -> None:
    st.subheader("Interprétations")
    st.caption("Quatre types distincts. Le jugement/validation est contrôlé par l'utilisateur.")
    analyses = project.get("analyses", [])
    analysis_ids = [a["analysis_id"] for a in analyses]
    interpretations = project.get("interpretations", [])

    for kind in KINDS:
        with st.expander(f"{KIND_LABELS[kind]} ({kind})", expanded=(kind == "observed")):
            items = [i for i in interpretations if i.get("kind") == kind]
            if items:
                st.dataframe(pd.DataFrame(items), use_container_width=True)
            else:
                st.info("Aucune interprétation pour ce type.")
            if not analysis_ids:
                st.warning("Rattachez d'abord une analyse pour ajouter une interprétation.")
                continue
            with st.form(f"add_interp_{kind}", clear_on_submit=True):
                analysis_id = st.selectbox("Analyse liée", analysis_ids, key=f"interp_a_{kind}")
                text = st.text_area("Texte", key=f"interp_t_{kind}")
                origin = st.selectbox("Origine", ["user", "ai_draft"], key=f"interp_o_{kind}")
                validated = st.checkbox("Validée par l'utilisateur", key=f"interp_v_{kind}")
                submitted = st.form_submit_button(f"Ajouter ({KIND_LABELS[kind]})")
            if submitted and text.strip():
                projects_service.add_interpretation(
                    ctx,
                    project_id,
                    interpretation_id=_new_id("int"),
                    analysis_id=analysis_id,
                    kind=kind,
                    text=text.strip(),
                    origin=origin,
                    validated_by_user=validated,
                )
                st.rerun()

    if interpretations:
        st.markdown("#### Modifier / supprimer une interprétation")
        iid = st.selectbox("Interprétation", [i["interpretation_id"] for i in interpretations], key="interp_edit_select")
        current = next(i for i in interpretations if i["interpretation_id"] == iid)
        new_text = st.text_area("Texte (édition)", value=current.get("text", ""), key="interp_edit_text")
        new_kind = st.selectbox("Type", KINDS, index=KINDS.index(current.get("kind", "observed")), format_func=lambda x: KIND_LABELS[x], key="interp_edit_kind")
        new_valid = st.checkbox("Validée par l'utilisateur", value=bool(current.get("validated_by_user")), key="interp_edit_valid")
        c1, c2 = st.columns(2)
        if c1.button("Enregistrer interprétation", key="interp_save"):
            projects_service.update_interpretation(ctx, project_id, iid, text=new_text, kind=new_kind, validated_by_user=new_valid)
            st.rerun()
        if c2.button("Supprimer interprétation", key="interp_delete"):
            projects_service.delete_interpretation(ctx, project_id, iid)
            st.rerun()


def _render_analyses_matrix(ctx, project_id: str, project: dict) -> None:
    st.subheader("Analyses du projet")
    analyses = analyses_service.list_analyses(ctx, project_id)
    known_ids = [str(a["analysis_id"]) for a in analyses if a.get("analysis_id")]
    links = projects_service.list_project_analysis_links(ctx, project_id)

    with st.expander("Rattacher une analyse existante"):
        if known_ids:
            aid = str(st.selectbox("Analyse à rattacher", known_ids, key="attach_aid"))
            title = st.text_input("Titre (optionnel)", key="attach_title")
            if st.button("Rattacher", key="attach_btn"):
                try:
                    projects_service.attach_analysis(ctx, project_id, aid, title=title or None)
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))
        else:
            st.info("Aucune analyse archivée dans ce projet.")

    if links:
        st.dataframe(pd.DataFrame(links), use_container_width=True)
        aid = str(st.selectbox("Analyse rattachée", [str(l["analysis_id"]) for l in links], key="link_edit_select"))
        current = next(l for l in links if l["analysis_id"] == aid)
        title = st.text_input("Titre", value=current.get("title") or "", key="link_title")
        included = st.checkbox("Inclure dans le rapport", value=bool(current.get("included_in_report", True)), key="link_included")
        order = st.number_input("Ordre", value=int(current.get("order", 0)), step=1, key="link_order")
        c1, c2 = st.columns(2)
        if c1.button("Mettre à jour le lien", key="link_save"):
            projects_service.update_analysis_link(ctx, project_id, aid, title=title or None, included_in_report=included, order=int(order))
            st.rerun()
        if c2.button("Exclure du projet", key="link_detach"):
            projects_service.detach_analysis(ctx, project_id, aid)
            st.rerun()

        # linking to objectives/hypotheses
        objectives = project.get("objectives", [])
        hypotheses = project.get("hypotheses", [])
        if objectives or hypotheses:
            st.markdown("#### Lier analyse ↔ objectifs / hypothèses")
            obj_ids = st.multiselect("Objectifs liés", [o["objective_id"] for o in objectives], default=current.get("objective_ids", []), key="link_objs")
            hyp_ids = st.multiselect("Hypothèses liées", [h["hypothesis_id"] for h in hypotheses], default=current.get("hypothesis_ids", []), key="link_hyps")
            if st.button("Enregistrer les liens", key="link_oh_save"):
                projects_service.link_analysis_to_objectives_hypotheses(ctx, project_id, aid, objective_ids=obj_ids, hypothesis_ids=hyp_ids)
                st.rerun()

    # Matrix
    st.subheader("Matrice objectifs ↔ analyses")
    objectives = project.get("objectives", [])
    if not objectives or not links:
        st.info("Ajoutez des objectifs et rattachez des analyses pour voir la matrice.")
        return
    rows = []
    for obj in objectives:
        row = {"objectif": obj["objective_id"], "texte": obj.get("text", "")[:60]}
        for link in links:
            row[link["analysis_id"][:8]] = "✅" if obj["objective_id"] in link.get("objective_ids", []) else ""
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), use_container_width=True)


def render() -> None:
    state.init_state()
    st.title("🗂️ Projet académique")
    ctx = state.runtime_context()

    project_id = _get_project_id(ctx)
    if not project_id:
        return

    project = projects_service.get_academic_project(ctx, project_id)
    st.caption(f"Projet: {project.get('title','')} | Type: {project.get('document_type','')} | ID: {project_id[:8]}")

    _render_objectives(ctx, project_id, project)
    st.markdown("---")
    project = projects_service.get_academic_project(ctx, project_id)
    _render_hypotheses(ctx, project_id, project)
    st.markdown("---")
    project = projects_service.get_academic_project(ctx, project_id)
    _render_interpretations(ctx, project_id, project)
    st.markdown("---")
    project = projects_service.get_academic_project(ctx, project_id)
    _render_analyses_matrix(ctx, project_id, project)

    st.markdown("---")
    st.caption("Le jugement utilisateur (hypothèses) est modifiable par l'utilisateur uniquement.")


if __name__ == "__main__":
    render()
