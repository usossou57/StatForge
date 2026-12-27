# Tests d’utilisabilité — Phase 33 (T33.7)

**Statut :** VALIDATION DÉCLARÉE PAR L'UTILISATEUR (sans preuve/protocole de session joint dans le dépôt)  
**Date de préparation :** 2026-12-26  
**Date de validation déclarée :** 2026-12-27  
**Branche :** `dev` (T33.1–T33.6 implémentées)

## Objectif

Vérifier que l’interface StatForge (navigation multipage T33) permet à des utilisateurs de réaliser le flux principal sans aide.

Critère de validation spec (T33.7) :
- 3 à 5 personnes, scénario import → analyse → comparaison.
- **Validé si : ≥ 3 terminent sans aide.**
- **Point de revue d’ADR-008** : documenter les blocages dus à Streamlit.

## Participants (à compléter)

| # | Profil (chercheur/étudiant/analyste) | Date | Durée | A terminé sans aide ? | Notes |
|---|---|---|---:|---|---|
| P1 |  |  |  | ⬜ Oui / ⬜ Non |  |
| P2 |  |  |  | ⬜ Oui / ⬜ Non |  |
| P3 |  |  |  | ⬜ Oui / ⬜ Non |  |
| P4 (optionnel) |  |  |  | ⬜ Oui / ⬜ Non |  |
| P5 (optionnel) |  |  |  | ⬜ Oui / ⬜ Non |  |

## Prérequis

- Application lancée : `PYTHONPATH=. uv run streamlit run app/ui/streamlit_app.py`
- Jeu de données de test fourni (CSV/XLSX) avec variables numériques et catégorielles.
- Clé LLM configurée si le test inclut la génération de plan via IA distante (sinon noter le blocage).
- Aucun accompagnement pendant le scénario (observer seulement).

## Scénario (à lire au participant)

> « Vous voulez analyser un jeu de données. Importez les données, lancez une analyse à partir d’une question, puis comparez des analyses. »

### Étapes observées

| Étape | Action attendue | Réussite sans aide | Blocage / observation |
|---|---|---|---|
| 1. Accueil | Comprendre le point d’entrée (créer/ouvrir/importer) | ⬜ |  |
| 2. Import | Importer le fichier depuis Données | ⬜ |  |
| 3. Dictionnaire | Vérifier l’aperçu/dictionnaire généré | ⬜ |  |
| 4. Analyse | Poser une question et générer un plan | ⬜ |  |
| 5. Exécution | Exécuter l’analyse | ⬜ |  |
| 6. Résultats | Consulter résultats/diagnostics/rapport/code | ⬜ |  |
| 7. Historique | Retrouver l’analyse dans l’historique/liste | ⬜ |  |
| 8. Comparaison | Comparer 2 analyses (ou comprendre pourquoi non comparable) | ⬜ |  |
| 9. Export/rejeu | Télécharger rapport/JSON ou comprendre le rejeu | ⬜ |  |

## Questions post-test (courtes)

1. Qu’est-ce qui était clair ?
2. Qu’est-ce qui était confus ?
3. À quel moment avez-vous hésité ?
4. Avez-vous compris pourquoi une comparaison peut être refusée ?
5. Que changeriez-vous en priorité ?

## Résultats (à compléter après exécution)

- Participants ayant terminé sans aide : `__/__`
- Critère T33.7 atteint (≥ 3 sans aide) : ⬜ Oui / ⬜ Non
- Décision : ⬜ Valider T33.7 / ⬜ Corriger puis refaire le test

## Revue ADR-008 — blocages dus à Streamlit (obligatoire)

ADR-008 (conserver Streamlit, option 1) — condition de révision : « T33.7 ou T41.5 montrent que des utilisateurs échouent à cause d’une limite de Streamlit non contournable. »

| # | Blocage observé | Lié à Streamlit ? | Contournable ? | Impact (faible/moyen/fort) | Action proposée |
|---|---|---|---|---|---|
| B1 |  | ⬜ Oui / ⬜ Non |  |  |  |
| B2 |  |  |  |  |  |
| B3 |  |  |  |  |  |

### Conclusion ADR-008 (à compléter)

- [ ] Aucun blocage Streamlit bloquant observé.
- [ ] Blocages contournables documentés (pas de révision ADR-008).
- [ ] Blocage non contournable observé → ouvrir révision ADR-008 (volet concerné uniquement).

**Conclusion :** _à compléter après exécution humaine._

## Limites connues avant test (pré-remplies)

- L’état de session peut être perdu au rechargement (comportement Streamlit, déjà noté ADR-008).
- Le rejeu d’analyse nécessite les données brutes en session (recharger le fichier source).
- Les pages Assistant/Références/Rapports/Paramètres sont masquées (non livrées en T33).
- Les messages moteur/labels registre restent en français (choix A-09).

## Améliorations à prévoir (backlog)

- [ ] Prévoir une vraie interface applicative (desktop/web) plus riche que Streamlit, avec une expérience proche d’un IDE moderne (style OpenCode / Cursor) : navigation fluide, édition plus puissante, interactions temps réel, meilleure gestion des sessions/états.
- [ ] Permettre de renommer un ancien projet.
- [ ] Faire évoluer l’UX vers une interface principale unique de type chatbot/conversation continue (toutes les manipulations sur une même page), au lieu de la navigation multi-pages.
