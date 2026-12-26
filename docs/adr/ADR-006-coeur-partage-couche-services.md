# ADR-006 — Un cœur métier partagé par une couche de services

- **Statut :** Accepté (révision 1.1, arbitragé en T30.4 ; défauts A-01..A-10 acceptés)
- **Liens :** Spec V3 §2.2, T32.1–T32.4, Phase 40

## Contexte
La V3 doit fonctionner en desktop et en web. La V1 impose un monolithe modulaire (T10) ; l’interface est en Streamlit.

## Problème
Éviter deux applications divergentes sans réécrire le moteur.

## Options
1. Deux bases de code. Coût double.
2. API HTTP (FastAPI) et frontend séparé. Propre, mais réécriture de l’interface et charge de sécurité.
3. Couche `app/services` en Python, appelée par la même interface dans les deux modes.

## Décision
Option 3. L’identité, le stockage et le mode sont portés par un `RuntimeContext` immuable. Les modules existants ne sont pas déplacés.

## Conséquences
- Desktop et web ne diffèrent que par le lanceur, l’authentification et les restrictions.
- Une API HTTP reste possible plus tard sans toucher au domaine.
- L’interface web hérite des limites de Streamlit.

## Condition de révision
Besoin d’un client non Python, ou d’une charge dépassant un processus unique.

## Précisions (révision 1.1)
- Deux volets de livraison sur le même cœur : Desktop (`v3.0.0`), puis Web (`v3.1.0`), sous réserve de A-10.
- Le code partagé garde les règles exigées par le web ; les critères propres au web ne bloquent pas le Desktop (spec §9.2).
