"""Page Analyses (T33.1) — planification, exécution, correction."""

from __future__ import annotations

from typing import Any, cast

import pandas as pd
import streamlit as st

from app.services import analyses as analyses_service
from app.ui.components import state


def _is_square_matrix(value: Any) -> bool:
    if not isinstance(value, dict) or not value:
        return False
    if not all(isinstance(v, dict) for v in value.values()):
        return False
    return all(
        isinstance(vv, (int, float, str, bool)) or vv is None
        for inner in value.values()
        for vv in inner.values()
    )


def _render_matrix_container(value: dict[str, Any]) -> bool:
    """Affiche un conteneur de matrices corrélation/p-value/IC en tableau lisible."""
    matrix_keys = {"correlation", "pvalue", "p_value", "ci_lower", "ci_upper"}
    if not set(value.keys()).issubset(matrix_keys | {"method"}):
        return False
    corr = value.get("correlation")
    if not _is_square_matrix(corr):
        return False
    pval = value.get("pvalue") if _is_square_matrix(value.get("pvalue")) else value.get("p_value")
    ci_lower = value.get("ci_lower") if _is_square_matrix(value.get("ci_lower")) else None
    ci_upper = value.get("ci_upper") if _is_square_matrix(value.get("ci_upper")) else None

    rows: list[dict[str, Any]] = []
    variables = list(corr.keys())
    for i, v1 in enumerate(variables):
        for v2 in variables[i + 1:]:
            row: dict[str, Any] = {"Variable 1": v1, "Variable 2": v2}
            row["Corrélation"] = corr.get(v1, {}).get(v2)
            if isinstance(pval, dict):
                row["p-value"] = pval.get(v1, {}).get(v2)
            if isinstance(ci_lower, dict):
                row["IC bas"] = ci_lower.get(v1, {}).get(v2)
            if isinstance(ci_upper, dict):
                row["IC haut"] = ci_upper.get(v1, {}).get(v2)
            rows.append(row)

    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
        with st.expander("Matrice complète", expanded=False):
            st.dataframe(pd.DataFrame(corr), use_container_width=True)
        return True
    st.dataframe(pd.DataFrame(corr), use_container_width=True)
    return True


def _render_complex_value(value: Any) -> None:
    if isinstance(value, dict):
        if value and all(isinstance(v, dict) for v in value.values()):
            inner_values = list(value.values())
            is_matrix = all(
                isinstance(vv, (int, float, str, bool)) or vv is None
                for inner in inner_values
                for vv in (inner.values() if isinstance(inner, dict) else [inner])
            )
            if is_matrix:
                try:
                    st.dataframe(pd.DataFrame(value), use_container_width=True)
                    return
                except Exception:
                    pass
            if _render_matrix_container(value):
                return
            priority = ["correlation", "estimate", "coefficients"]
            keys = list(value.keys())
            ordered = [k for k in priority if k in keys] + [k for k in keys if k not in priority]
            for i, subkey in enumerate(ordered):
                subval = value[subkey]
                label = str(subkey).replace("_", " ").title()
                if i == 0:
                    st.markdown(f"**{label}**")
                    _render_complex_value(subval)
                else:
                    with st.expander(label, expanded=False):
                        _render_complex_value(subval)
            return
        try:
            st.dataframe(pd.DataFrame([value]), use_container_width=True)
        except Exception:
            st.json(value)
    elif isinstance(value, list):
        st.json(value)
    else:
        st.write(value)


def _render_loaded_readonly(result: Any) -> None:
    st.info(
        "ℹ️ Analyse sauvegardée chargée (lecture seule). Les données brutes ne sont pas stockées dans le projet : "
        "pour relancer/modifier une analyse, rechargez le fichier source dans 'Upload & Dictionnaire'."
    )
    st.markdown(
        f"**Question :** {state.get('research_question', '') or getattr(result, 'research_question', '')}"
    )
    st.markdown(f"**Méthode :** {getattr(result, 'method', 'Inconnue')}")
    st.markdown(f"**Taille échantillon :** {getattr(result, 'sample_size', 'N/A')}")
    st.markdown("---")
    st.subheader("Résultats chargés")

    st.markdown("### Métriques du modèle")
    model_metrics = getattr(result, "model_metrics", None)
    if model_metrics:
        metrics_items = list(model_metrics.items())
        scalar_metrics = [
            (k, v) for k, v in metrics_items
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        ]
        complex_metrics = [(k, v) for k, v in metrics_items if (k, v) not in scalar_metrics]
        if scalar_metrics:
            cols = st.columns(min(3, len(scalar_metrics)))
            for i, (metric, value) in enumerate(scalar_metrics[:3]):
                with cols[i % len(cols)]:
                    st.metric(
                        label=str(metric).replace("_", " ").title(),
                        value=f"{value:.4f}" if isinstance(value, float) else value,
                    )
            if len(scalar_metrics) > 3:
                st.dataframe(pd.DataFrame(scalar_metrics, columns=["Métrique", "Valeur"]), use_container_width=True)
        for metric, value in complex_metrics:
            with st.expander(str(metric), expanded=False):
                _render_complex_value(value)
        if not scalar_metrics and not complex_metrics:
            st.info("Aucune métrique disponible.")
    else:
        st.info("Aucune métrique disponible.")

    st.markdown("### Coefficients estimés")
    estimates = getattr(result, "estimates", None)
    if estimates:
        first_val = next(iter(estimates.values()))
        if isinstance(first_val, dict):
            for name, matrix in estimates.items():
                with st.expander(str(name), expanded=True):
                    if isinstance(matrix, dict):
                        try:
                            st.dataframe(pd.DataFrame(matrix), use_container_width=True)
                        except Exception:
                            st.json(matrix)
                    else:
                        st.write(matrix)
        else:
            rows = []
            for var_name, estimate in estimates.items():
                se = (result.standard_errors or {}).get(var_name, 0.0) if getattr(result, "standard_errors", None) else 0.0
                p_value = (result.p_values or {}).get(var_name, 1.0) if getattr(result, "p_values", None) else 1.0
                ci = (result.confidence_intervals or {}).get(var_name, (0.0, 0.0)) if getattr(result, "confidence_intervals", None) else (0.0, 0.0)

                def _fmt(v: Any, fmt: str) -> str:
                    return format(v, fmt) if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)

                ci_text = (
                    f"[{_fmt(ci[0], '.4f')}, {_fmt(ci[1], '.4f')}]"
                    if isinstance(ci, (tuple, list)) and len(ci) == 2
                    else str(ci)
                )
                rows.append(
                    {
                        "Variable": var_name,
                        "Estimation": _fmt(estimate, ".4f"),
                        "Erreur Std.": _fmt(se, ".4f"),
                        "IC 95%": ci_text,
                        "p-value": _fmt(p_value, ".4e"),
                        "Significatif": "✅" if isinstance(p_value, (int, float)) and p_value < 0.05 else "❌",
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
    else:
        st.info("Aucun coefficient disponible.")

    diagnostics = getattr(result, "diagnostics", None)
    if diagnostics:
        st.markdown("### Diagnostics")
        for diag in diagnostics:
            severity = getattr(getattr(diag, "severity", None), "value", str(getattr(diag, "severity", "")))
            severity_emoji = {"certain_issue": "🔴", "probable_issue": "🟠", "warning": "🟡", "information": "🔵"}.get(severity, "")
            st.markdown(f"{severity_emoji} **[{severity}]** {getattr(diag, 'code', '')}: {getattr(diag, 'message', str(diag))}")
    warnings = getattr(result, "warnings", None)
    if warnings:
        st.markdown("### Avertissements")
        for warning in warnings:
            st.warning(warning)
    code = getattr(result, "generated_code", None)
    if code:
        st.markdown("### Code reproductible")
        st.code(code, language="python")


def _render_methods_catalog(data_dictionary: Any | None) -> None:
    with st.expander("📚 Recherche de méthodes", expanded=False):
        query = st.text_input(
            "Rechercher (méthode, famille, mot-clé)",
            key="method_search_query",
            placeholder="ex: régression, correlation, survie...",
        )
        families = ["Toutes"] + sorted({m["family"] for m in analyses_service.list_methods_summary(state.runtime_context())})
        family = st.selectbox("Famille", families, key="method_search_family")
        only_compatible = st.checkbox(
            "Afficher uniquement les méthodes compatibles avec les données chargées",
            value=bool(data_dictionary),
            disabled=data_dictionary is None,
            key="method_search_compatible_only",
        )
        items = analyses_service.search_methods_catalog(
            state.runtime_context(),
            query=query,
            family=None if family == "Toutes" else family,
            data_dictionary=data_dictionary,
            compatible_only=bool(only_compatible and data_dictionary is not None),
        )
        st.caption(f"{len(items)} méthode(s)")
        for item in items:
            label = f"{item['method_id']} — {item['label_fr']} ({item['family']})"
            if not item["available"]:
                cmd = item.get("install_command") or ""
                st.markdown(
                    f"- :gray[{label}]  \n  Indisponible. Installation : `{cmd}`"
                )
            elif data_dictionary is not None and not item["compatible"]:
                st.markdown(
                    f"- :gray[{label}]  \n  Non compatible avec les données actuelles."
                )
            else:
                st.markdown(f"- **{item['method_id']}** — {item['label_fr']} ({item['family']})")


def render() -> None:
    state.init_state()
    st.title("🔍 Analyses")

    _render_methods_catalog(state.get("data_dictionary"))

    if not state.get("file_uploaded", False):
        current_result = state.get("current_result")
        if current_result is not None:
            _render_loaded_readonly(current_result)
            return
        st.warning(
            "⚠️ Veuillez d'abord uploader un fichier dans la page 'Upload & Dictionnaire' "
            "ou charger une analyse sauvegardée depuis la page 'Projets'."
        )
        return

    ctx = state.runtime_context()
    df = cast(pd.DataFrame, state.get("df"))
    data_dictionary = state.get("data_dictionary")
    project_id = state.get("current_project_id")

    if df is None or data_dictionary is None or not project_id:
        st.error("❌ Données ou dictionnaire manquant. Veuillez re-uploader votre fichier.")
        return

    st.markdown(f"**Dataset :** {state.get('dataset_name', 'Inconnu')}")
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
    if st.button("🤖 Générer un plan d'analyse", type="primary", key="generate_plan_btn"):
        if not research_question:
            st.warning("Veuillez d'abord poser une question.")
        else:
            with st.spinner("Génération du plan d'analyse via le LLM..."):
                try:
                    plan = analyses_service.generate_analysis_plan(
                        ctx, research_question, data_dictionary, provider_name=provider_name
                    )
                    chat = list(state.get("chat_history", []))
                    chat.append({"role": "user", "content": research_question})
                    state.update(current_plan=plan, research_question=research_question, chat_history=chat)
                    st.success("✅ Plan d'analyse généré avec succès !")
                except Exception as e:
                    if str(e).startswith("Clé API"):
                        st.error(f"❌ {e}")
                        st.stop()
                    st.error(f"❌ Erreur lors de la génération du plan : {e}")
                    st.exception(e)

    plan = state.get("current_plan")
    if plan is not None:
        if state.get("plan_just_regenerated"):
            st.success("✅ Plan régénéré avec la clarification. Le nouveau plan est affiché ci-dessous.")
            state.set_value("plan_just_regenerated", False)
        if analyses_service.plan_needs_clarification(ctx, plan):
            st.warning("⚠️ Le plan a une confiance faible. Une clarification est nécessaire.")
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
            if st.button("🔄 Régénérer le plan avec la clarification", key="regenerate_plan_btn"):
                if clarification:
                    with st.spinner("Régénération du plan d'analyse..."):
                        try:
                            provider_name = state.get("llm_provider_name", "Groq")
                            new_plan = analyses_service.generate_analysis_plan(
                                ctx,
                                clarification,
                                data_dictionary,
                                provider_name=provider_name,
                            )
                            chat = list(state.get("chat_history", []))
                            chat.append({"role": "user", "content": clarification})
                            state.update(
                                current_plan=new_plan,
                                research_question=clarification,
                                chat_history=chat,
                                plan_just_regenerated=True,
                            )
                            st.rerun()
                        except Exception as e:
                            st.error(f"❌ Erreur lors de la régénération : {e}")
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
                    st.markdown(f"**Catégorie de référence :** `{plan.reference_category}`")

            st.markdown("### Justification")
            st.info(plan.rationale)

            if plan.assumptions_to_check:
                st.markdown("### Hypothèses théoriques de la méthode")
                st.markdown("*Ces hypothèses sont listées par le LLM à titre indicatif.*")
                for assumption in plan.assumptions_to_check:
                    st.markdown(f"- {assumption}")

            st.markdown("---")
            st.subheader("3. Exécution de l'analyse")
            if st.button("▶️ Exécuter l'analyse", type="primary", key="execute_analysis_btn"):
                with st.spinner("Exécution de l'analyse statistique..."):
                    try:
                        analysis_id, result = analyses_service.execute_analysis(
                            ctx,
                            project_id,
                            df,
                            plan,
                            research_question=plan.research_question,
                            dataset_name=state.get("dataset_name", "dataset"),
                        )
                        chat = list(state.get("chat_history", []))
                        chat.append({"role": "assistant", "content": f"Analyse exécutée : {plan.proposed_method}"})
                        state.update(current_result=result, current_analysis_id=analysis_id, chat_history=chat)
                        st.success("✅ Analyse exécutée avec succès !")
                    except Exception as e:
                        st.error(f"❌ Erreur lors de l'exécution : {e}")
                        st.exception(e)

            result = state.get("current_result")
            if result is not None:
                st.markdown("---")
                st.subheader("4. Résultats de l'analyse")
                st.markdown("### Métriques du modèle")
                if result.model_metrics:
                    metrics_items = list(result.model_metrics.items())
                    scalar_metrics = [
                        (k, v)
                        for k, v in metrics_items
                        if isinstance(v, (int, float)) and not isinstance(v, bool)
                    ]
                    complex_metrics = [(k, v) for k, v in metrics_items if (k, v) not in scalar_metrics]
                    if scalar_metrics:
                        cols = st.columns(min(3, len(scalar_metrics)))
                        for i, (metric, value) in enumerate(scalar_metrics[:3]):
                            with cols[i % len(cols)]:
                                st.metric(
                                    label=str(metric).replace("_", " ").title(),
                                    value=f"{value:.4f}" if isinstance(value, float) else value,
                                )
                        if len(scalar_metrics) > 3:
                            st.dataframe(
                                pd.DataFrame(scalar_metrics, columns=["Métrique", "Valeur"]),
                                use_container_width=True,
                            )
                    for metric, value in complex_metrics:
                        with st.expander(str(metric), expanded=False):
                            _render_complex_value(value)
                    if not scalar_metrics and not complex_metrics:
                        st.info("Aucune métrique disponible.")
                else:
                    st.info("Aucune métrique disponible.")

                st.markdown("### Coefficients estimés")
                if result.estimates:
                    first_val = next(iter(result.estimates.values()))
                    if isinstance(first_val, dict):
                        for name, matrix in result.estimates.items():
                            with st.expander(f"{name}", expanded=True):
                                if isinstance(matrix, dict):
                                    try:
                                        st.dataframe(pd.DataFrame(matrix), use_container_width=True)
                                    except Exception:
                                        st.json(matrix)
                                else:
                                    st.write(matrix)
                    else:
                        coefficients_data = []
                        for var_name in result.estimates.keys():
                            estimate = result.estimates.get(var_name)
                            se = (result.standard_errors or {}).get(var_name, 0.0)
                            p_value = (result.p_values or {}).get(var_name, 1.0)
                            ci = (result.confidence_intervals or {}).get(var_name, (0.0, 0.0))

                            def _fmt_num(v: Any, fmt: str) -> str:
                                return format(v, fmt) if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)

                            ci_text = (
                                f"[{_fmt_num(ci[0], '.4f')}, {_fmt_num(ci[1], '.4f')}]"
                                if isinstance(ci, (tuple, list)) and len(ci) == 2
                                else str(ci)
                            )
                            coefficients_data.append(
                                {
                                    "Variable": var_name,
                                    "Estimation": _fmt_num(estimate, ".4f"),
                                    "Erreur Std.": _fmt_num(se, ".4f"),
                                    "IC 95%": ci_text,
                                    "p-value": _fmt_num(p_value, ".4e"),
                                    "Significatif": "✅" if isinstance(p_value, (int, float)) and p_value < 0.05 else "❌",
                                }
                            )
                        st.dataframe(pd.DataFrame(coefficients_data), use_container_width=True)
                else:
                    st.info("Aucun coefficient disponible.")

                if result.diagnostics:
                    st.markdown("### Diagnostics")
                    for diag in result.diagnostics:
                        severity_emoji = {"certain_issue": "🔴", "probable_issue": "🟠", "warning": "🟡", "information": "🔵"}.get(diag.severity.value, "")
                        st.markdown(f"{severity_emoji} **[{diag.severity.value}]** {diag.code}: {diag.message}")
                if result.warnings:
                    st.markdown("### Avertissements")
                    for warning in result.warnings:
                        st.warning(warning)

                st.markdown("### Code reproductible")
                st.code(result.generated_code, language="python")

                correction_proposal = analyses_service.propose_analysis_correction(ctx, result.diagnostics, plan)
                if correction_proposal:
                    st.markdown("---")
                    st.subheader("⚠️ Correction proposée")
                    st.warning(
                        f"**Action :** {correction_proposal['action']}\n\n"
                        f"**Raison :** {correction_proposal['rationale']}\n\n"
                        f"**Déclenchée par :** {correction_proposal['triggered_by']} "
                        f"(sévérité: {correction_proposal['triggered_severity']})"
                    )
                    auto_executable = correction_proposal.get("action") in {"run_firth_logistic"}
                    if auto_executable:
                        confirmation = st.checkbox(
                            "Je confirme que je souhaite appliquer cette correction",
                            key="correction_confirmation",
                        )
                        if st.button("✅ Appliquer la correction", disabled=not confirmation):
                            with st.spinner("Application de la correction..."):
                                try:
                                    corrected_result = analyses_service.apply_analysis_correction(
                                        ctx, df, data_dictionary, correction_proposal, confirmed=True
                                    )
                                    state.update(current_result=corrected_result, current_analysis_id=None)
                                    st.success("✅ Correction appliquée avec succès !")
                                    st.rerun()
                                except Exception as e:
                                    st.error(f"❌ Erreur lors de l'application de la correction : {e}")
                                    st.exception(e)
                    else:
                        st.info(
                            "Cette correction est proposée à titre d'action manuelle : "
                            "elle n'est pas exécutable automatiquement pour le moment."
                        )

                st.markdown("---")
                if st.button("📊 Voir les résultats complets", key="generate_report_btn"):
                    state.request_navigation("results")
                    st.rerun()

    chat_history = state.get("chat_history", [])
    if chat_history:
        st.markdown("---")
        st.subheader("💬 Historique de la conversation")
        for msg in chat_history:
            if msg["role"] == "user":
                st.markdown(f"**Vous :** {msg['content']}")
            elif msg["role"] == "assistant":
                st.markdown(f"**Assistant :** {msg['content']}")
        if st.button("🗑️ Effacer l'historique", key="clear_history_btn"):
            state.update(chat_history=[], current_plan=None, current_result=None, current_analysis_id=None)
            st.rerun()


if __name__ == "__main__":
    render()
