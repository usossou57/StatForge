"""Application Streamlit principale de StatForge.

Interface utilisateur pour l'IDE Statistique, respectant les contraintes :
- T8 : aucun DataFrame brut n'est envoyé au LLM
- T14 : confirmation humaine obligatoire pour les corrections
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pandas as pd
import streamlit as st

from app.core.context import RuntimeContext
from app.services import analyses as analyses_service
from app.services import data as data_service
from app.services import projects as projects_service
from app.services import reports as reports_service


def _runtime_context() -> RuntimeContext:
    """Contexte desktop local implicite pour cette session UI."""
    return RuntimeContext(
        mode="desktop",
        user_id="local",
        data_root=Path.home() / ".local" / "share" / "statforge",
    )


def _load_analysis_entry(
    ctx: RuntimeContext, entry: dict[str, Any]
) -> Any:
    """Charge une analyse archivée et met à jour l'état de session.

    Si l'analyse appartient à un autre projet que le projet courant, les
    données en mémoire sont réinitialisées pour éviter d'associer un
    résultat à un jeu de données qui n'est pas le sien.
    """
    result = analyses_service.load_analysis_result(
        ctx, entry["project_id"], entry["analysis_id"]
    )
    if st.session_state.get("current_project_id") != entry["project_id"]:
        st.session_state["df"] = None
        st.session_state["file_uploaded"] = False
        st.session_state["current_dataset_id"] = None
        st.session_state["dataset_overview"] = None
        st.session_state["data_dictionary"] = None
        st.session_state["uploaded_file_id"] = None
    st.session_state["current_project_id"] = entry["project_id"]
    st.session_state["current_analysis_id"] = entry["analysis_id"]
    st.session_state["dataset_name"] = entry.get("dataset_name") or "Inconnu"
    st.session_state["current_result"] = result
    st.session_state["research_question"] = entry.get("research_question") or ""
    return result


# ──────────────────────────────────────────────────────────────────────
# Configuration de la page
# ─────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="StatForge — IDE Statistique",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ──────────────────────────────────────────────────────────────────────
# Initialisation de la session
# ──────────────────────────────────────────────────────────────────────

if "file_uploaded" not in st.session_state:
    st.session_state["file_uploaded"] = False

if "df" not in st.session_state:
    st.session_state["df"] = None

if "dataset_name" not in st.session_state:
    st.session_state["dataset_name"] = None

if "data_dictionary" not in st.session_state:
    st.session_state["data_dictionary"] = None

if "profile" not in st.session_state:
    st.session_state["profile"] = None

if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

if "current_plan" not in st.session_state:
    st.session_state["current_plan"] = None

if "current_result" not in st.session_state:
    st.session_state["current_result"] = None

if "current_project_id" not in st.session_state:
    st.session_state["current_project_id"] = None

if "current_dataset_id" not in st.session_state:
    st.session_state["current_dataset_id"] = None

if "current_analysis_id" not in st.session_state:
    st.session_state["current_analysis_id"] = None

if "dataset_overview" not in st.session_state:
    st.session_state["dataset_overview"] = None

if "uploaded_file_id" not in st.session_state:
    st.session_state["uploaded_file_id"] = None

if "just_updated_project_id" not in st.session_state:
    st.session_state["just_updated_project_id"] = None

if "just_updated_count" not in st.session_state:
    st.session_state["just_updated_count"] = 0

if "transform_log" not in st.session_state:
    st.session_state["transform_log"] = None

if "undo_stack" not in st.session_state:
    st.session_state["undo_stack"] = []

if "redo_stack" not in st.session_state:
    st.session_state["redo_stack"] = []

# Navigation : clés stables (SANS émojis) pour éviter les mismatch Unicode
if "current_page" not in st.session_state:
    st.session_state["current_page"] = "upload"

if "navigate_to" not in st.session_state:
    st.session_state["navigate_to"] = None


# ──────────────────────────────────────────────────────────────────────
# Sidebar — Navigation robuste
# ──────────────────────────────────────────────────────────────────────

st.sidebar.title("📊 StatForge")
st.sidebar.markdown("IDE Statistique Intelligent")
st.sidebar.markdown("---")

# T27.6 — Navigateur de méthodes
with st.sidebar.expander("📚 Navigateur de méthodes"):
    try:
        _ctx = _runtime_context()
        _methods = analyses_service.list_methods_summary(_ctx)
        _families = sorted({m["family"] for m in _methods})
        _fam = st.selectbox("Famille", ["Toutes"] + _families, key="method_browser_family")
        _shown = _methods if _fam == "Toutes" else [m for m in _methods if m["family"] == _fam]
        st.caption(f"{len(_shown)} méthode(s)")
        for _m in _shown[:50]:
            st.markdown(f"- **{_m['method_id']}** — {_m['label_fr']}")
        if len(_shown) > 50:
            st.caption(f"… +{len(_shown)-50} autres")
    except Exception as _e:
        st.caption(f"Catalogue indisponible: {_e}")

# T27.7 — Aide contextuelle
with st.sidebar.expander("❓ Aide contextuelle"):
    _page = st.session_state.get("current_page")
    _help = {
        "upload": "Importez un fichier CSV/Excel/Parquet. Vérifiez les types détectés dans le dictionnaire avant l'analyse.",
        "donnees": "Éditez les données puis cliquez sur 'Appliquer'. Chaque modification est journalisée; utilisez Annuler/Rétablir.",
        "analyse": "Décrivez votre question. L'IA propose un plan (méthode + variables) ; vous confirmez avant exécution.",
        "rapport": "Générez un rapport à partir du dernier résultat. Les exports sont produits localement.",
    }
    st.markdown(_help.get(_page or "", "Sélectionnez une page."))

st.sidebar.markdown("---")

# Mapping clés stables ↔ labels avec émojis
PAGES_KEYS = ["upload", "donnees", "analyse", "rapport", "projets"]
PAGES_LABELS = ["📁 Upload & Dictionnaire", "🧮 Données", "🔍 Analyse", "📝 Rapport", "🗂️ Projets"]

# Navigation programmatique (consommée une seule fois)
if st.session_state["navigate_to"] is not None:
    target = st.session_state["navigate_to"]
    if target in PAGES_KEYS:
        st.session_state["current_page"] = target
        st.session_state["nav_radio"] = PAGES_LABELS[PAGES_KEYS.index(target)]
    st.session_state["navigate_to"] = None

# Vérification défensive : si la clé n'est pas valide, on reset
if st.session_state["current_page"] not in PAGES_KEYS:
    st.session_state["current_page"] = "upload"

# Initialisation/alignement du widget de navigation
expected_label = PAGES_LABELS[PAGES_KEYS.index(st.session_state["current_page"])]
if "nav_radio" not in st.session_state:
    st.session_state["nav_radio"] = expected_label

# Radio de navigation (clé stable pour éviter le double-clic)
selected_label = st.sidebar.radio(
    "Navigation",
    PAGES_LABELS,
    key="nav_radio",
)

# Synchronisation : label sélectionné → clé stable
st.session_state["current_page"] = PAGES_KEYS[PAGES_LABELS.index(selected_label)]

# Bouton de réinitialisation
if st.sidebar.button("🗑️ Réinitialiser la session"):
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.session_state["current_page"] = "upload"
    st.session_state["navigate_to"] = None
    st.rerun()


# ─────────────────────────────────────────────────────────────────────
# Page 1 : Upload & Dictionnaire de données
# ──────────────────────────────────────────────────────────────────────

if st.session_state["current_page"] == "upload":
    st.title("📁 Upload de fichier et dictionnaire de données")
    st.markdown(
        "Importez votre fichier de données (CSV, Excel, SPSS) pour générer "
        "automatiquement un dictionnaire de données structuré."
    )
    st.markdown("---")

    uploaded_file = st.file_uploader(
        "Choisissez un fichier",
        type=["csv", "xlsx", "xls", "sav"],
        help="Formats supportés : CSV, Excel (XLSX/XLS), SPSS (SAV)",
    )

    ctx = _runtime_context()
    if uploaded_file is not None:
        upload_identity = getattr(uploaded_file, "file_id", None) or (
            uploaded_file.name,
            getattr(uploaded_file, "size", None),
        )
        if upload_identity != st.session_state.get("uploaded_file_id"):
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
                df = data_service.load_dataset(
                    ctx, project_id_created, dataset_id
                )

                st.session_state["df"] = df
                st.session_state["dataset_name"] = uploaded_file.name
                st.session_state["file_uploaded"] = True
                st.session_state["current_project_id"] = project_id_created
                st.session_state["current_dataset_id"] = dataset_id
                st.session_state["current_analysis_id"] = None
                st.session_state["dataset_overview"] = overview
                st.session_state["uploaded_file_id"] = upload_identity

                st.session_state["data_dictionary"] = None
                st.session_state["profile"] = None
                st.session_state["chat_history"] = []
                st.session_state["current_plan"] = None
                st.session_state["current_result"] = None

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

    if st.session_state.get("file_uploaded", False):
        df = st.session_state["df"]

        if df is None:
            st.error("❌ Données non disponibles. Veuillez re-uploader votre fichier.")
            st.stop()

        overview_state = st.session_state.get("dataset_overview")
        if not isinstance(overview_state, dict):
            project_id = st.session_state.get("current_project_id")
            dataset_id = st.session_state.get("current_dataset_id")
            if project_id and dataset_id:
                try:
                    overview_state = data_service.get_dataset_overview(
                        ctx, project_id, dataset_id
                    )
                    st.session_state["dataset_overview"] = overview_state
                except Exception as e:
                    st.error(
                        f"❌ Erreur lors de la génération du dictionnaire : {e}"
                    )
                    st.exception(e)
                    st.stop()
            else:
                st.error(
                    "❌ Données non disponibles. Veuillez re-uploader votre fichier."
                )
                st.stop()
        overview = overview_state

        st.session_state["data_dictionary"] = overview["dictionary"]
        st.session_state["profile"] = overview["profile"]
        data_dictionary = overview["dictionary"]

        st.subheader("👁️ Aperçu des données")
        st.dataframe(overview["preview"], use_container_width=True)
        st.markdown(
            f"*Affichage des 10 premières lignes sur {overview['rows']}.*"
        )

        st.subheader(" Dictionnaire de données")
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
        variables_df = pd.DataFrame(overview["variables_table"])
        st.dataframe(variables_df, use_container_width=True)

        st.subheader("📊 Statistiques descriptives")
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Variables numériques**")
            if overview["numeric_describe"] is not None:
                st.dataframe(
                    overview["numeric_describe"], use_container_width=True
                )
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

    else:
        st.info("👆 Uploadez un fichier pour commencer.")
        st.markdown("---")
        st.subheader("📋 Structure attendue")
        st.markdown("""
        Votre fichier doit contenir :
        - **Variables numériques** : âge, revenu, score, etc.
        - **Variables catégorielles** : genre, groupe, traitement, etc.
        - **Variable cible (outcome)** : la variable à expliquer/prédire
        """)


# ──────────────────────────────────────────────────────────────────────
# Page 2 : Données (T27.5)
# ──────────────────────────────────────────────────────────────────────

elif st.session_state["current_page"] == "donnees":
    st.title("🧮 Données")
    st.markdown("Éditez les données, suivez le journal des transformations et annulez/rétablissez.")

    if st.session_state.get("df") is None:
        if st.session_state.get("current_result") is not None:
            st.info(
                "ℹ️ Une analyse est chargée, mais les données brutes ne sont pas stockées dans le projet. "
                "Rechargez le fichier source dans 'Upload & Dictionnaire' pour accéder à l'édition des données."
            )
        else:
            st.warning("⚠️ Veuillez d'abord uploader un fichier dans la page 'Upload & Dictionnaire'.")
        st.stop()

    ctx = _runtime_context()
    project_id = st.session_state.get("current_project_id")
    dataset_id = st.session_state.get("current_dataset_id")
    if not project_id or not dataset_id:
        st.error(
            "❌ Données non disponibles. Veuillez re-uploader votre fichier."
        )
        st.stop()

    try:
        view = data_service.get_dataset_edit_view(ctx, project_id, dataset_id)
    except Exception as e:
        st.error(f"❌ Impossible de charger les données : {e}")
        st.exception(e)
        st.stop()

    editor_df = cast(pd.DataFrame, view["df"])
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
                    st.session_state["df"] = updated_df
                    st.session_state["dataset_overview"] = None
                    st.success(f"Modification appliquée ({step.step_id}).")
                    st.rerun()
            except Exception as e:
                st.error(f"❌ Impossible d'appliquer les modifications : {e}")
                st.exception(e)
    with col_b:
        if st.button("↩️ Annuler", disabled=not view["can_undo"]):
            try:
                restored = data_service.undo_dataset_edit(
                    ctx, project_id, dataset_id
                )
                if restored is not None:
                    st.session_state["df"] = restored
                    st.session_state["dataset_overview"] = None
                    st.rerun()
            except Exception as e:
                st.error(f"❌ Impossible d'annuler la modification : {e}")
                st.exception(e)
    with col_c:
        if st.button("↪️ Rétablir", disabled=not view["can_redo"]):
            try:
                restored = data_service.redo_dataset_edit(
                    ctx, project_id, dataset_id
                )
                if restored is not None:
                    st.session_state["df"] = restored
                    st.session_state["dataset_overview"] = None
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


# ──────────────────────────────────────────────────────────────────────
# Page 2 : Analyse (T10.2)
# ──────────────────────────────────────────────────────────────────────

elif st.session_state["current_page"] == "analyse":
    st.title("🔍 Analyse statistique")

    if not st.session_state.get("file_uploaded", False):
        if st.session_state.get("current_result") is not None:
            st.info(
                "ℹ️ Analyse sauvegardée chargée (lecture seule). Les données brutes ne sont pas stockées dans le projet : "
                "pour relancer/modifier une analyse, rechargez le fichier source dans 'Upload & Dictionnaire'."
            )
            result = st.session_state["current_result"]
            st.markdown(f"**Question :** {st.session_state.get('research_question', '') or getattr(result, 'research_question', '')}")
            st.markdown(f"**Méthode :** {getattr(result, 'method', 'Inconnue')}")
            st.markdown(f"**Taille échantillon :** {getattr(result, 'sample_size', 'N/A')}")

            st.markdown("---")
            st.subheader("Résultats chargés")

            st.markdown("### Métriques du modèle")
            if getattr(result, "model_metrics", None):
                col1, col2, col3 = st.columns(3)
                metrics_list = list(result.model_metrics.items())
                for i, (metric, value) in enumerate(metrics_list[:3]):
                    with [col1, col2, col3][i]:
                        st.metric(
                            label=str(metric).replace("_", " ").title(),
                            value=f"{value:.4f}" if isinstance(value, float) else value,
                        )
                if len(metrics_list) > 3:
                    st.dataframe(pd.DataFrame(metrics_list, columns=["Métrique", "Valeur"]), use_container_width=True)
            else:
                st.info("Aucune métrique disponible.")

            st.markdown("### Coefficients estimés")
            if getattr(result, "estimates", None):
                coefficients_data = []
                for var_name, estimate in result.estimates.items():
                    se = result.standard_errors.get(var_name, 0.0) if getattr(result, "standard_errors", None) else 0.0
                    p_value = result.p_values.get(var_name, 1.0) if getattr(result, "p_values", None) else 1.0
                    ci = result.confidence_intervals.get(var_name, (0.0, 0.0)) if getattr(result, "confidence_intervals", None) else (0.0, 0.0)
                    coefficients_data.append(
                        {
                            "Variable": var_name,
                            "Estimation": f"{estimate:.4f}" if isinstance(estimate, (int, float)) else estimate,
                            "Erreur Std.": f"{se:.4f}" if isinstance(se, (int, float)) else se,
                            "IC 95%": f"[{ci[0]:.4f}, {ci[1]:.4f}]" if isinstance(ci, (tuple, list)) and len(ci) == 2 else ci,
                            "p-value": f"{p_value:.4e}" if isinstance(p_value, (int, float)) else p_value,
                            "Significatif": "✅" if isinstance(p_value, (int, float)) and p_value < 0.05 else "❌",
                        }
                    )
                st.dataframe(pd.DataFrame(coefficients_data), use_container_width=True)
            else:
                st.info("Aucun coefficient disponible.")

            if getattr(result, "diagnostics", None):
                st.markdown("### Diagnostics")
                for diag in result.diagnostics:
                    severity = getattr(getattr(diag, "severity", None), "value", str(getattr(diag, "severity", "")))
                    severity_emoji = {"certain_issue": "🔴", "probable_issue": "🟠", "warning": "🟡", "information": "🔵"}.get(severity, "")
                    code = getattr(diag, "code", "")
                    message = getattr(diag, "message", str(diag))
                    st.markdown(f"{severity_emoji} **[{severity}]** {code}: {message}")

            if getattr(result, "warnings", None):
                st.markdown("### Avertissements")
                for warning in result.warnings:
                    st.warning(warning)

            if getattr(result, "generated_code", None):
                st.markdown("### Code reproductible")
                st.code(result.generated_code, language="python")
            st.stop()
        st.warning(
            "⚠️ Veuillez d'abord uploader un fichier dans la page 'Upload & Dictionnaire' "
            "ou charger une analyse sauvegardée depuis la page 'Projets'."
        )
        st.stop()

    ctx = _runtime_context()
    df = cast(pd.DataFrame, st.session_state.get("df"))
    data_dictionary = st.session_state.get("data_dictionary")
    project_id = st.session_state.get("current_project_id")

    if df is None or data_dictionary is None or not project_id:
        st.error(
            "❌ Données ou dictionnaire manquant. Veuillez re-uploader votre fichier."
        )
        st.stop()

    st.markdown(f"**Dataset :** {st.session_state.get('dataset_name', 'Inconnu')}")
    st.markdown(f"**Variables disponibles :** {len(data_dictionary.variables)}")
    st.markdown("---")

    st.subheader("1. Question de recherche")
    st.markdown("Posez votre question en langage naturel.")

    research_question = st.text_area(
        "Votre question :",
        height=100,
        placeholder="Ex: Quel est l'effet de l'âge et du niveau d'éducation sur le revenu annuel ?",
        key="research_question_input",
    )

    st.subheader("2. Plan d'analyse proposé")

    provider_name = st.selectbox("Fournisseur LLM", ["Groq", "Gemini", "DeepSeek"], key="llm_provider_name")
    if st.button(
        "🤖 Générer un plan d'analyse", type="primary", key="generate_plan_btn"
    ):
        if not research_question:
            st.warning("Veuillez d'abord poser une question.")
        else:
            with st.spinner("Génération du plan d'analyse via le LLM..."):
                try:
                    plan = analyses_service.generate_analysis_plan(
                        ctx,
                        research_question,
                        data_dictionary,
                        provider_name=provider_name,
                    )

                    st.session_state["current_plan"] = plan
                    st.session_state["research_question"] = research_question
                    st.session_state["chat_history"].append(
                        {"role": "user", "content": research_question}
                    )
                    st.success("✅ Plan d'analyse généré avec succès !")

                except Exception as e:
                    if str(e).startswith("Clé API"):
                        st.error(f"❌ {e}")
                        st.stop()
                    st.error(f"❌ Erreur lors de la génération du plan : {e}")
                    st.exception(e)

    if st.session_state["current_plan"] is not None:
        plan = st.session_state["current_plan"]

        if analyses_service.plan_needs_clarification(ctx, plan):
            st.warning(
                "⚠️ Le plan a une confiance faible. Une clarification est nécessaire."
            )
            st.markdown("**Question reformulée par le LLM :**")
            st.info(plan.research_question)
            st.markdown("**Raison de la faible confiance :**")
            st.info(plan.rationale)

            clarification = st.text_area(
                "Veuillez clarifier votre question :",
                height=100,
                placeholder="Ex: Je veux étudier l'effet de l'âge sur le revenu, en contrôlant pour le genre.",
                key="clarification_input",
            )

            if st.button(
                "🔄 Régénérer le plan avec la clarification", key="regenerate_plan_btn"
            ):
                if clarification:
                    st.session_state["research_question"] = clarification
                    st.rerun()
                else:
                    st.warning("Veuillez fournir une clarification.")
        else:
            st.markdown("### Plan proposé")
            col1, col2 = st.columns(2)

            with col1:
                st.markdown(f"**Question reformulée :** {plan.research_question}")
                st.markdown(f"**Méthode proposée :** `{plan.proposed_method}`")
                st.markdown(f"**Design d'étude :** {plan.study_design}")
                st.markdown(f"**Confiance :** {plan.confidence}")

            with col2:
                st.markdown(f"**Variable cible (outcome) :** `{plan.outcome_variable}`")
                st.markdown(
                    f"**Prédicteurs ({len(plan.predictor_variables)}) :** {', '.join(f'`{p}`' for p in plan.predictor_variables)}"
                )
                if plan.reference_category:
                    st.markdown(
                        f"**Catégorie de référence :** `{plan.reference_category}`"
                    )

            st.markdown("### Justification")
            st.info(plan.rationale)

            if plan.assumptions_to_check:
                st.markdown("### Hypothèses théoriques de la méthode")
                st.markdown(
                    "*Ces hypothèses sont listées par le LLM à titre indicatif.*"
                )
                for assumption in plan.assumptions_to_check:
                    st.markdown(f"- {assumption}")

            st.markdown("---")
            st.subheader("3. Exécution de l'analyse")

            if st.button(
                "▶️ Exécuter l'analyse", type="primary", key="execute_analysis_btn"
            ):
                with st.spinner("Exécution de l'analyse statistique..."):
                    try:
                        analysis_id, result = analyses_service.execute_analysis(
                            ctx,
                            project_id,
                            df,
                            plan,
                            research_question=plan.research_question,
                            dataset_name=st.session_state.get(
                                "dataset_name", "dataset"
                            ),
                        )

                        st.session_state["current_result"] = result
                        st.session_state["current_analysis_id"] = analysis_id
                        st.session_state["chat_history"].append(
                            {
                                "role": "assistant",
                                "content": f"Analyse exécutée : {plan.proposed_method}",
                            }
                        )
                        st.success("✅ Analyse exécutée avec succès !")

                    except Exception as e:
                        st.error(f"❌ Erreur lors de l'exécution : {e}")
                        st.exception(e)

            if st.session_state["current_result"] is not None:
                result = st.session_state["current_result"]

                st.markdown("---")
                st.subheader("4. Résultats de l'analyse")

                st.markdown("### Métriques du modèle")
                if result.model_metrics:
                    col1, col2, col3 = st.columns(3)
                    metrics_list = list(result.model_metrics.items())
                    for i, (metric, value) in enumerate(metrics_list[:3]):
                        with [col1, col2, col3][i]:
                            st.metric(
                                label=metric.replace("_", " ").title(),
                                value=f"{value:.4f}"
                                if isinstance(value, float)
                                else value,
                            )
                else:
                    st.info("Aucune métrique disponible.")

                st.markdown("### Coefficients estimés")
                if result.estimates:
                    coefficients_data = []
                    for var_name in result.estimates.keys():
                        estimate = result.estimates[var_name]
                        se = result.standard_errors.get(var_name, 0.0)
                        p_value = result.p_values.get(var_name, 1.0)
                        ci = result.confidence_intervals.get(var_name, (0.0, 0.0))

                        coefficients_data.append(
                            {
                                "Variable": var_name,
                                "Estimation": f"{estimate:.4f}",
                                "Erreur Std.": f"{se:.4f}",
                                "IC 95%": f"[{ci[0]:.4f}, {ci[1]:.4f}]",
                                "p-value": f"{p_value:.4e}",
                                "Significatif": "✅" if p_value < 0.05 else "❌",
                            }
                        )
                    st.dataframe(
                        pd.DataFrame(coefficients_data), use_container_width=True
                    )
                else:
                    st.info("Aucun coefficient disponible.")

                if result.diagnostics:
                    st.markdown("### Diagnostics")
                    for diag in result.diagnostics:
                        severity_emoji = {
                            "certain_issue": "🔴",
                            "probable_issue": "🟠",
                            "warning": "🟡",
                            "information": "🔵",
                        }.get(diag.severity.value, "")
                        st.markdown(
                            f"{severity_emoji} **[{diag.severity.value}]** {diag.code}: {diag.message}"
                        )

                if result.warnings:
                    st.markdown("### Avertissements")
                    for warning in result.warnings:
                        st.warning(warning)

                st.markdown("### Code reproductible")
                st.code(result.generated_code, language="python")

                correction_proposal = analyses_service.propose_analysis_correction(
                    ctx, result.diagnostics, plan
                )

                if correction_proposal:
                    st.markdown("---")
                    st.subheader("⚠️ Correction proposée")
                    st.warning(
                        f"**Action :** {correction_proposal['action']}\n\n"
                        f"**Raison :** {correction_proposal['rationale']}\n\n"
                        f"**Déclenchée par :** {correction_proposal['triggered_by']} "
                        f"(sévérité: {correction_proposal['triggered_severity']})"
                    )

                    confirmation = st.checkbox(
                        "Je confirme que je souhaite appliquer cette correction",
                        key="correction_confirmation",
                    )

                    if st.button(
                        "✅ Appliquer la correction", disabled=not confirmation
                    ):
                        with st.spinner("Application de la correction..."):
                            try:
                                corrected_result = (
                                    analyses_service.apply_analysis_correction(
                                        ctx,
                                        df,
                                        data_dictionary,
                                        correction_proposal,
                                        confirmed=True,
                                    )
                                )
                                st.session_state["current_result"] = corrected_result
                                st.session_state["current_analysis_id"] = None
                                st.success("✅ Correction appliquée avec succès !")
                                st.rerun()
                            except Exception as e:
                                st.error(
                                    f"❌ Erreur lors de l'application de la correction : {e}"
                                )
                                st.exception(e)

                st.markdown("---")
                # Redirection programmatique robuste vers la page Rapport
                if st.button(
                    "📝 Générer un rapport complet", key="generate_report_btn"
                ):
                    st.session_state["navigate_to"] = "rapport"
                    st.rerun()

    if st.session_state["chat_history"]:
        st.markdown("---")
        st.subheader("💬 Historique de la conversation")
        for msg in st.session_state["chat_history"]:
            if msg["role"] == "user":
                st.markdown(f"**Vous :** {msg['content']}")
            elif msg["role"] == "assistant":
                st.markdown(f"**Assistant :** {msg['content']}")

        if st.button("🗑️ Effacer l'historique", key="clear_history_btn"):
            st.session_state["chat_history"] = []
            st.session_state["current_plan"] = None
            st.session_state["current_result"] = None
            st.session_state["current_analysis_id"] = None
            st.rerun()


# ──────────────────────────────────────────────────────────────────────
# Page Projets (T27.6)
# ──────────────────────────────────────────────────────────────────────

elif st.session_state["current_page"] == "projets":
    st.title("🗂️ Projets")
    st.markdown("Liste des analyses sauvegardées (projets) et réouverture.")

    ctx = _runtime_context()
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

        def _load_selected_project() -> tuple[bool, str]:
            selected_meta = next(
                (entry for entry in analyses if entry["analysis_id"] == selected),
                None,
            )
            if selected_meta is None:
                return False, "Projet introuvable."
            try:
                result = _load_analysis_entry(ctx, selected_meta)
            except Exception as exc:
                return False, f"Erreur lors du chargement : {exc}"
            return (
                True,
                f"Projet chargé : {selected_meta['analysis_id']} ({result.method}).",
            )

        col_load, col_open = st.columns(2)
        with col_load:
            if st.button("📂 Charger", key="project_load_btn"):
                ok, msg = _load_selected_project()
                if ok:
                    st.success(msg + " Rendez-vous sur la page Rapport pour voir le résultat.")
                else:
                    st.error(msg)
        with col_open:
            if st.button("📂 Charger et ouvrir", key="project_load_open_btn"):
                ok, msg = _load_selected_project()
                if ok:
                    st.session_state["navigate_to"] = "rapport"
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

    st.markdown("---")
    st.caption("La sauvegarde automatique du projet courant est effectuée après chaque analyse exécutée.")

# ──────────────────────────────────────────────────────────────────────
# Page 3 : Rapport (T10.3 + T11.1 + T11.2 + T13 + T14)
# ──────────────────────────────────────────────────────────────────────

elif st.session_state["current_page"] == "rapport":
    st.title("📝 Génération de rapport")

    if st.session_state.get("current_result") is None:
        st.warning("⚠️ Aucun résultat disponible.")
        st.markdown("---")
        st.info(
            "Cette page génère un rapport professionnel à partir des résultats "
            "d'une analyse statistique. Exécutez une analyse dans la page 'Analyse' "
            "ou chargez une analyse sauvegardée depuis la page 'Projets'."
        )
        st.stop()

    if not st.session_state.get("file_uploaded", False):
        st.info(
            "ℹ️ Analyse chargée sans fichier de données en mémoire. "
            "Le rapport reste disponible ; pour rejouer/modifier les données, rechargez le fichier source dans 'Upload & Dictionnaire'."
        )

    ctx = _runtime_context()
    result = st.session_state["current_result"]
    dataset_name = st.session_state.get("dataset_name", "Inconnu")
    project_id = st.session_state.get("current_project_id")
    dataset_id = st.session_state.get("current_dataset_id")

    st.markdown(f"**Dataset :** {dataset_name}")
    st.markdown(f"**Méthode :** {result.method}")
    st.markdown("---")

    st.subheader("1. Format du rapport")
    report_format = st.radio(
        "Choisissez le format de sortie :",
        ["HTML", "Markdown"],
        horizontal=True,
        key="report_format",
    )

    st.subheader("2. Rapport généré")
    try:
        report_content = reports_service.generate_report(
            ctx, result, report_format.lower()
        )

        if report_format == "HTML":
            st.components.v1.html(report_content, height=800, scrolling=True)
        else:
            st.markdown(report_content)

        st.markdown("---")
        st.subheader("3. Téléchargement")

        if report_format == "HTML":
            st.download_button(
                label="📥 Télécharger le rapport HTML",
                data=report_content,
                file_name=f"rapport_{result.method}_{dataset_name.replace('.', '_')}.html",
                mime="text/html",
            )
        else:
            st.download_button(
                label="📥 Télécharger le rapport Markdown",
                data=report_content,
                file_name=f"rapport_{result.method}_{dataset_name.replace('.', '_')}.md",
                mime="text/markdown",
            )
    except Exception as e:
        st.error(f"❌ Erreur lors de la génération du rapport : {e}")
        st.exception(e)

    st.markdown("---")
    st.subheader("4. Visualisations statistiques")
    try:
        if not project_id:
            raise RuntimeError("Projet introuvable pour la visualisation.")
        plot_bytes = reports_service.generate_coefficient_plot(
            ctx, project_id, result
        )
        if plot_bytes:
            st.image(
                plot_bytes,
                caption=f"Visualisation — {result.method}",
                use_container_width=True,
            )
            st.download_button(
                label="📥 Télécharger le graphique (PNG)",
                data=plot_bytes,
                file_name=f"visualisation_{result.method}.png",
                mime="image/png",
            )
        else:
            st.info("Aucun graphique généré.")
    except Exception as e:
        st.warning(f"️ Impossible de générer le graphique : {e}")

    # ──────────────────────────────────────────────────────────────────────
    # Étape 5 : Code reproductible + exécution sandboxée (T13 + T14)
    # ──────────────────────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("5. Code reproductible et exécution sécurisée")
    st.markdown(
        "Ce code Python peut être exécuté indépendamment pour reproduire l'analyse. "
        "Cliquez sur le bouton ci-dessous pour l'exécuter dans un environnement sécurisé (sandbox)."
    )

    st.code(result.generated_code, language="python")

    st.download_button(
        label="📥 Télécharger le script Python",
        data=result.generated_code,
        file_name=f"analyse_{result.method}.py",
        mime="text/plain",
    )

    # Exécution sécurisée via le sandbox (Phase 13/14)
    st.markdown("---")
    st.subheader("▶️ Exécution dans le sandbox de sécurité")

    if st.button(
        "▶️ Exécuter le code reproductible", type="primary", key="run_sandbox_btn"
    ):
        try:
            if not project_id:
                raise RuntimeError("Projet introuvable pour l'exécution.")
            with st.spinner("Exécution sécurisée en cours (timeout 15s)..."):
                sandbox_result = reports_service.run_analysis_sandbox(
                    ctx,
                    project_id,
                    result,
                    dataset_id=dataset_id,
                )

            st.markdown("### Résultat de l'exécution")

            if sandbox_result["success"]:
                st.success("✅ Code exécuté avec succès !")
                if sandbox_result["stdout"].strip():
                    st.markdown("**Sortie standard (stdout) :**")
                    st.code(sandbox_result["stdout"], language="bash")
                else:
                    st.info("Le code s'est exécuté sans produire de sortie texte.")
            else:
                st.error("❌ L'exécution a échoué.")

            if sandbox_result["stderr"].strip():
                st.markdown("**Sortie d'erreur / Avertissements (stderr) :**")
                st.warning(sandbox_result["stderr"])

        except ValueError as e:
            st.error(f"️ **Code bloqué par le sandbox de sécurité :**\n{e}")
            st.markdown(
                "*Le code généré contient des opérations interdites (réseau, système, eval, etc.).*"
            )
        except Exception as e:
            st.error(f"❌ Erreur inattendue lors de l'exécution : {e}")
            st.exception(e)

    # ──────────────────────────────────────────────────────────────────────
    # Étape 6 : Métadonnées et traçabilité
    # ──────────────────────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("6. Métadonnées et traçabilité")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Informations techniques**")
        st.markdown(f"- **Méthode :** {result.method}")
        st.markdown(f"- **Taille d'échantillon :** {result.sample_size}")
        st.markdown(f"- **Variables :** {len(result.variables)}")

    with col2:
        st.markdown("**Versions logicielles**")
        if result.software_versions:
            for software, version in result.software_versions.items():
                st.markdown(f"- **{software}** : {version}")
        else:
            st.info("Aucune information de version disponible.")

    # ──────────────────────────────────────────────────────────────────────
    # Étape 7 : Sauvegarde du projet (T11.1)
    # ──────────────────────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("7. Sauvegarde du projet")
    st.markdown(
        "Sauvegardez cette analyse pour pouvoir la rejouer à l'identique plus tard."
    )

    if st.button("💾 Sauvegarder l'analyse", key="save_analysis_btn"):
        try:
            if not project_id:
                raise RuntimeError("Projet introuvable.")
            saved_analysis_id = st.session_state.get("current_analysis_id")
            if not saved_analysis_id:
                loc_df = st.session_state.get("df")
                if loc_df is None:
                    raise ValueError(
                        "Données manquantes pour l'archivage de l'analyse."
                    )
                saved_analysis_id = analyses_service.archive_analysis_result(
                    ctx,
                    project_id,
                    cast(pd.DataFrame, loc_df),
                    result,
                    research_question=st.session_state.get(
                        "research_question", "Inconnue"
                    ),
                    dataset_name=st.session_state.get(
                        "dataset_name", "Inconnu"
                    ),
                )
                st.session_state["current_analysis_id"] = saved_analysis_id
            project_json = analyses_service.export_analysis_json(
                ctx, project_id, saved_analysis_id
            )
            st.success(f"✅ Projet sauvegardé : `{saved_analysis_id}`")

            st.download_button(
                label="📥 Télécharger le projet (JSON)",
                data=project_json,
                file_name=f"{saved_analysis_id}.json",
                mime="application/json",
            )

        except Exception as e:
            st.error(f"❌ Erreur lors de la sauvegarde : {e}")
            st.exception(e)

    # ──────────────────────────────────────────────────────────────────────
    # Étape 8 : Rejeu de l'analyse (T11.1) — Version déterministe
    # ──────────────────────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("8. Rejeu de l'analyse")
    st.markdown(
        "Rejouez cette analyse à l'identique via `execute_tool` (T9). "
        "Les résultats doivent être strictement identiques à l'exécution originale."
    )

    if st.button("🔄 Rejouer l'analyse", key="replay_analysis_btn"):
        try:
            if not project_id:
                raise RuntimeError("Projet introuvable.")
            loc_df = st.session_state.get("df")
            if loc_df is None:
                st.error("❌ Données manquantes pour le rejeu de l'analyse.")
                st.stop()
            replay_analysis_id = st.session_state.get("current_analysis_id")
            if not replay_analysis_id:
                replay_analysis_id = analyses_service.archive_analysis_result(
                    ctx,
                    project_id,
                    cast(pd.DataFrame, loc_df),
                    result,
                    research_question=st.session_state.get(
                        "research_question", "Inconnue"
                    ),
                    dataset_name=st.session_state.get(
                        "dataset_name", "Inconnu"
                    ),
                )
                st.session_state["current_analysis_id"] = replay_analysis_id

            with st.spinner("Rejeu de l'analyse..."):
                replayed_result = analyses_service.replay_analysis(
                    ctx,
                    project_id,
                    replay_analysis_id,
                    cast(pd.DataFrame, loc_df),
                )

            st.success("✅ Analyse rejouée avec succès !")

            replay_state = analyses_service.get_analysis_replay_state(
                ctx, project_id, replay_analysis_id
            )
            final_count = replay_state["replay_count"]
            st.success(
                f"✅ Rejeu réussi ! Compteur mis à jour : {final_count} rejeu(s)."
            )
            st.session_state["just_updated_project_id"] = replay_analysis_id
            st.session_state["just_updated_count"] = final_count

            # Comparaison
            st.markdown("### Comparaison original vs rejeu")
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Original**")
                for var_name, estimate in result.estimates.items():
                    st.markdown(f"- `{var_name}`: {estimate:.6f}")
            with col2:
                st.markdown("**Rejeu**")
                for var_name, estimate in replayed_result.estimates.items():
                    st.markdown(f"- `{var_name}`: {estimate:.6f}")

            estimates_match = all(
                abs(result.estimates.get(k, 0) - replayed_result.estimates.get(k, 0))
                < 1e-10
                for k in set(
                    list(result.estimates.keys())
                    + list(replayed_result.estimates.keys())
                )
            )

            if estimates_match:
                st.success(
                    "✅ Les résultats sont **identiques** (à 1e-10 près). Reproductibilité confirmée !"
                )
            else:
                st.warning("⚠️ Les résultats diffèrent légèrement.")

        except Exception as e:
            st.error(f"❌ Erreur lors du rejeu : {e}")
            st.exception(e)

    # ──────────────────────────────────────────────────────────────────────
    # Étape 9 : Historique des analyses (T11.2)
    # ─────────────────────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("9. Historique des analyses")

    # Bouton pour rafraîchir l'affichage (utile après rechargement de page)
    if st.button(
        "🔄 Rafraîchir l'affichage de l'historique",
        key="refresh_history_btn",
        type="secondary",
    ):
        st.rerun()

    try:
        history = analyses_service.get_analysis_history(ctx)
        stats = history["stats"]
        entries = history["entries"]

        if stats["total_analyses"] > 0:
            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Total analyses", stats["total_analyses"])
            with col2:
                st.metric("Méthodes différentes", len(stats["by_method"]))
            with col3:
                st.metric(
                    "Rejeux effectués",
                    stats.get(
                        "total_replays",
                        sum(entry.get("replay_count", 0) for entry in entries),
                    ),
                )

            if stats["by_method"]:
                st.markdown("**Répartition par méthode :**")
                for method, count in sorted(stats["by_method"].items()):
                    st.markdown(f"- `{method}` : {count}")

            st.markdown("---")
            st.markdown("**Analyses récentes :**")

            for entry in entries[:10]:
                display_count = entry.get("replay_count", 0)
                entry_key = f"{entry['project_id']}_{entry['analysis_id']}"
                with st.expander(
                    f"{entry['analysis_id']} — {entry['method']} ({entry.get('status', 'success')})",
                    expanded=False,
                ):
                    st.markdown(
                        f"**Question :** {entry.get('research_question') or ''}"
                    )
                    st.markdown(f"**Dataset :** {entry.get('dataset_name') or 'Inconnu'}")
                    st.markdown(f"**Hash :** `{entry.get('dataset_hash') or 'N/A'}`")
                    st.markdown(
                        f"**Timestamp :** {entry.get('timestamp') or entry.get('created_at')}"
                    )
                    st.markdown(f"**Rejeux :** {display_count}")

                    col_load, col_open = st.columns(2)
                    with col_load:
                        if st.button(
                            "📂 Charger", key=f"load_{entry_key}"
                        ):
                            try:
                                _load_analysis_entry(ctx, entry)
                                st.success(
                                    f"Analyse {entry['analysis_id']} chargée. Rendez-vous sur la page Rapport pour voir le résultat."
                                )
                                st.rerun()
                            except Exception as e:
                                st.error(f"Erreur lors du chargement : {e}")
                    with col_open:
                        if st.button(
                            "📂 Charger et ouvrir", key=f"load_open_{entry_key}"
                        ):
                            try:
                                _load_analysis_entry(ctx, entry)
                                st.session_state["navigate_to"] = "rapport"
                                st.success(
                                    f"Analyse {entry['analysis_id']} chargée."
                                )
                                st.rerun()
                            except Exception as e:
                                st.error(f"Erreur lors du chargement : {e}")
        else:
            st.info("Aucune analyse sauvegardée pour le moment.")

    except Exception as e:
        st.warning(f"⚠️ Impossible de charger l'historique : {e}")
