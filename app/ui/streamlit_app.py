"""Point d'entrée Streamlit StatForge (T33.1).

Navigation multipage : les pages sont définies ici et l'état est centralisé
via ``app.ui.components.state``.
"""

from __future__ import annotations

import streamlit as st

from app.ui.components import state
from app.ui.pages import analyses, data, home, project, results

st.set_page_config(
    page_title="StatForge — IDE Statistique",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

state.init_state()

PAGES = {
    "home": st.Page(home.render, title="Accueil", icon="🏠", url_path="home", default=True),
    "project": st.Page(project.render, title="Projet", icon="🗂️", url_path="projet"),
    "data": st.Page(data.render, title="Données", icon="🧮", url_path="donnees"),
    "analyses": st.Page(analyses.render, title="Analyses", icon="🔍", url_path="analyses"),
    "results": st.Page(results.render, title="Résultats", icon="📊", url_path="resultats"),
    # Pages non encore livrées (T33+): Assistant, Références, Rapports, Paramètres.
}
URL_TO_KEY = {page_obj.url_path: key for key, page_obj in PAGES.items()}

page = st.navigation(list(PAGES.values()))
current_key = URL_TO_KEY.get(page.url_path, "home")

with st.sidebar:
    st.markdown(f"**Projet ouvert :** {state.current_project_label()}")

    with st.expander("📚 Navigateur de méthodes"):
        try:
            from app.services import analyses as analyses_service

            methods = analyses_service.list_methods_summary(state.runtime_context())
            families = sorted({m["family"] for m in methods})
            family = st.selectbox("Famille", ["Toutes"] + families, key="method_browser_family")
            shown = methods if family == "Toutes" else [m for m in methods if m["family"] == family]
            st.caption(f"{len(shown)} méthode(s)")
            for item in shown[:50]:
                st.markdown(f"- **{item['method_id']}** — {item['label_fr']}")
            if len(shown) > 50:
                st.caption(f"… +{len(shown)-50} autres")
        except Exception as exc:
            st.caption(f"Catalogue indisponible: {exc}")

    with st.expander("❓ Aide contextuelle"):
        help_text = {
            "home": "Créez ou ouvrez un projet, puis importez des données pour démarrer.",
            "data": "Importez un fichier ou éditez les données. Chaque modification est journalisée ; utilisez Annuler/Rétablir.",
            "analyses": "Décrivez votre question. L'IA propose un plan (méthode + variables) ; vous confirmez avant exécution.",
            "results": "Consultez les résultats, générez un rapport, exportez ou rejouez une analyse.",
            "project": "Ouvrez une analyse sauvegardée d'un projet existant.",
        }
        st.markdown(help_text.get(current_key, "Sélectionnez une page."))

    if st.button("🗑️ Réinitialiser la session"):
        state.reset_session()
        st.rerun()

# Navigation programmatique demandée par les pages.
target = state.get("navigate_to")
if target in PAGES and target != current_key:
    state.set_value("navigate_to", None)
    st.switch_page(PAGES[target])

page.run()
