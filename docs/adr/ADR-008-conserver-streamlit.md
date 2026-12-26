# ADR-008 — Conserver Streamlit pour la V3

- **Statut :** Accepté (révision 1.1, arbitragé en T30.4 ; défauts A-01..A-10 acceptés)
- **Liens :** T33.1, T33.7

## Contexte
L’interface V1/V2 est en Streamlit. La discussion recommande de ne pas migrer sans preuve de blocage.

## Problème
Faut-il changer de framework pour l’interface académique ?

## Options
1. Streamlit, réorganisé en pages.
2. NiceGUI. Réécriture de l’interface.
3. React avec API. Réécriture et second langage.

## Décision
Option 1. La logique sort de l’interface (ADR-006), ce qui limite le coût d’un changement futur.

## Conséquences
- Pas d’éditeur de texte riche : édition par blocs.
- Gestion de session limitée ; comportement au rechargement à documenter.
- Peu de contrôle fin de la mise en page.

## Condition de révision
T33.7 ou T41.5 montrent que des utilisateurs échouent à cause d’une limite de Streamlit non contournable.

## Précisions (révision 1.1)
- En web, l’état de session est perdu au rechargement ; T39.0 vérifie les autres comportements sur la version installée avant toute authentification.
- Si T39.0 échoue, cette décision et l’ADR-012 sont réexaminées, pour le volet Web seulement.
