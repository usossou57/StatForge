"""Page Résultats (T33.1) — rapport, export, sandbox, rejeu, historique."""

from __future__ import annotations

from typing import cast

import pandas as pd
import streamlit as st

from app.services import analyses as analyses_service
from app.services import reports as reports_service
from app.ui.components import state
from app.ui.components.helpers import load_analysis_entry


def render() -> None:
    state.init_state()
    st.title("📊 Résultats")

    result = state.get("current_result")
    if result is None:
        st.warning("⚠️ Aucun résultat disponible.")
        st.markdown("---")
        st.info(
            "Cette page affiche les résultats d'une analyse statistique. "
            "Exécutez une analyse dans la page 'Analyses' "
            "ou chargez une analyse sauvegardée depuis la page 'Projet'."
        )
        return

    if not state.get("file_uploaded", False):
        st.info(
            "ℹ️ Analyse chargée sans fichier de données en mémoire. "
            "Le rapport reste disponible ; pour rejouer/modifier les données, rechargez le fichier source dans 'Données'."
        )

    ctx = state.runtime_context()
    dataset_name = state.get("dataset_name", "Inconnu")
    project_id = state.get("current_project_id")
    dataset_id = state.get("current_dataset_id")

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
        report_content = reports_service.generate_report(ctx, result, report_format.lower())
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
                file_name=f"rapport_{result.method}_{str(dataset_name).replace('.', '_')}.html",
                mime="text/html",
            )
        else:
            st.download_button(
                label="📥 Télécharger le rapport Markdown",
                data=report_content,
                file_name=f"rapport_{result.method}_{str(dataset_name).replace('.', '_')}.md",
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
        plot_bytes = reports_service.generate_coefficient_plot(ctx, project_id, result)
        if plot_bytes:
            st.image(plot_bytes, caption=f"Visualisation — {result.method}", use_container_width=True)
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

    st.markdown("---")
    st.subheader("▶️ Exécution dans le sandbox de sécurité")
    if st.button("▶️ Exécuter le code reproductible", type="primary", key="run_sandbox_btn"):
        try:
            if not project_id:
                raise RuntimeError("Projet introuvable pour l'exécution.")
            with st.spinner("Exécution sécurisée en cours (timeout 15s)..."):
                sandbox_result = reports_service.run_analysis_sandbox(
                    ctx, project_id, result, dataset_id=dataset_id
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
            st.error(f"️ **Code bloqué par le sandbox de sécurité :**\\n{e}")
            st.markdown("*Le code généré contient des opérations interdites (réseau, système, eval, etc.).*")
        except Exception as e:
            st.error(f"❌ Erreur inattendue lors de l'exécution : {e}")
            st.exception(e)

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

    st.markdown("---")
    st.subheader("7. Sauvegarde du projet")
    st.markdown("Sauvegardez cette analyse pour pouvoir la rejouer à l'identique plus tard.")
    if st.button("💾 Sauvegarder l'analyse", key="save_analysis_btn"):
        try:
            if not project_id:
                raise RuntimeError("Projet introuvable.")
            saved_analysis_id = state.get("current_analysis_id")
            if not saved_analysis_id:
                loc_df = state.get("df")
                if loc_df is None:
                    raise ValueError("Données manquantes pour l'archivage de l'analyse.")
                saved_analysis_id = analyses_service.archive_analysis_result(
                    ctx,
                    project_id,
                    cast(pd.DataFrame, loc_df),
                    result,
                    research_question=state.get("research_question", "Inconnue"),
                    dataset_name=state.get("dataset_name", "Inconnu"),
                )
                state.set_value("current_analysis_id", saved_analysis_id)
            project_json = analyses_service.export_analysis_json(ctx, project_id, saved_analysis_id)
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
            loc_df = state.get("df")
            if loc_df is None:
                st.error("❌ Données manquantes pour le rejeu de l'analyse.")
                st.stop()
            replay_analysis_id = state.get("current_analysis_id")
            if not replay_analysis_id:
                replay_analysis_id = analyses_service.archive_analysis_result(
                    ctx,
                    project_id,
                    cast(pd.DataFrame, loc_df),
                    result,
                    research_question=state.get("research_question", "Inconnue"),
                    dataset_name=state.get("dataset_name", "Inconnu"),
                )
                state.set_value("current_analysis_id", replay_analysis_id)

            with st.spinner("Rejeu de l'analyse..."):
                replayed_result = analyses_service.replay_analysis(
                    ctx, project_id, replay_analysis_id, cast(pd.DataFrame, loc_df)
                )

            st.success("✅ Analyse rejouée avec succès !")
            replay_state = analyses_service.get_analysis_replay_state(ctx, project_id, replay_analysis_id)
            final_count = replay_state["replay_count"]
            st.success(f"✅ Rejeu réussi ! Compteur mis à jour : {final_count} rejeu(s).")
            state.update(just_updated_project_id=replay_analysis_id, just_updated_count=final_count)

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
                abs(result.estimates.get(k, 0) - replayed_result.estimates.get(k, 0)) < 1e-10
                for k in set(list(result.estimates.keys()) + list(replayed_result.estimates.keys()))
            )
            if estimates_match:
                st.success("✅ Les résultats sont **identiques** (à 1e-10 près). Reproductibilité confirmée !")
            else:
                st.warning("⚠️ Les résultats diffèrent légèrement.")
        except Exception as e:
            st.error(f"❌ Erreur lors du rejeu : {e}")
            st.exception(e)

    st.markdown("---")
    st.subheader("9. Comparaison d'analyses")
    st.markdown(
        "Comparez 2 à 4 analyses du même projet (même famille, même variable réponse, même effectif). "
        "Aucun modèle n'est désigné automatiquement comme meilleur."
    )
    compare_project_id = state.get("current_project_id")
    if compare_project_id:
        try:
            all_entries = analyses_service.list_all_analyses(ctx)
            project_entries = [e for e in all_entries if e.get("project_id") == compare_project_id]
            options = {
                f"{e.get('analysis_id', '')[:8]} — {e.get('method', '')} — {e.get('research_question', '')[:60]}": e.get("analysis_id")
                for e in project_entries
                if e.get("analysis_id")
            }
            selected_labels = st.multiselect(
                "Analyses à comparer (2 à 4)",
                list(options.keys()),
                key="compare_analysis_ids",
            )
            selected_ids = [options[label] for label in selected_labels]
            if st.button("Comparer les analyses sélectionnées", key="compare_analyses_btn"):
                if len(selected_ids) < 2 or len(selected_ids) > 4:
                    st.error("Sélectionnez entre 2 et 4 analyses.")
                else:
                    try:
                        comparison = analyses_service.compare_analyses(ctx, compare_project_id, selected_ids)
                        table = comparison.get("comparison_table", [])
                        if isinstance(table, list) and table:
                            # Ne pas afficher is_best / ne pas désigner de meilleur modèle.
                            rows = []
                            for row in table:
                                if not isinstance(row, dict):
                                    continue
                                rows.append({k: v for k, v in row.items() if k != "is_best"})
                            st.dataframe(pd.DataFrame(rows), use_container_width=True)
                        else:
                            st.info("Aucun tableau de comparaison disponible.")
                        st.caption("Critères non comparables : familles différentes, variables réponses différentes ou effectifs différents.")
                    except Exception as exc:
                        st.error(f"Comparaison impossible : {exc}")
        except Exception as exc:
            st.warning(f"Impossible de charger les analyses pour comparaison : {exc}")
    else:
        st.info("Ouvrez un projet pour comparer ses analyses.")

    st.markdown("---")
    st.subheader("10. Historique des analyses")
    if st.button("🔄 Rafraîchir l'affichage de l'historique", key="refresh_history_btn", type="secondary"):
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
                    stats.get("total_replays", sum(entry.get("replay_count", 0) for entry in entries)),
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
                    st.markdown(f"**Question :** {entry.get('research_question') or ''}")
                    st.markdown(f"**Dataset :** {entry.get('dataset_name') or 'Inconnu'}")
                    st.markdown(f"**Hash :** `{entry.get('dataset_hash') or 'N/A'}`")
                    st.markdown(f"**Timestamp :** {entry.get('timestamp') or entry.get('created_at')}")
                    st.markdown(f"**Rejeux :** {display_count}")

                    col_load, col_open = st.columns(2)
                    with col_load:
                        if st.button("📂 Charger", key=f"load_{entry_key}"):
                            try:
                                load_analysis_entry(entry)
                                st.success(
                                    f"Analyse {entry['analysis_id']} chargée. Rendez-vous sur la page Résultats pour voir le résultat."
                                )
                                st.rerun()
                            except Exception as e:
                                st.error(f"Erreur lors du chargement : {e}")
                    with col_open:
                        if st.button("📂 Charger et ouvrir", key=f"load_open_{entry_key}"):
                            try:
                                load_analysis_entry(entry)
                                state.request_navigation("results")
                                st.success(f"Analyse {entry['analysis_id']} chargée.")
                                st.rerun()
                            except Exception as e:
                                st.error(f"Erreur lors du chargement : {e}")
        else:
            st.info("Aucune analyse sauvegardée pour le moment.")
    except Exception as e:
        st.warning(f"⚠️ Impossible de charger l'historique : {e}")


if __name__ == "__main__":
    render()
