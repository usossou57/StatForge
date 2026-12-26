# ADR-009 — Le projet académique complète le projet existant

- **Statut :** Accepté (révision 1.1, arbitragé en T30.4 ; défauts A-01..A-10 acceptés)
- **Liens :** T26, T27, T34.1–T34.5

## Contexte
La V1 sauvegarde analyses et historique. La V3 ajoute objectifs, hypothèses, références et documents.

## Problème
Étendre le format existant ou en ajouter un ?

## Options
1. Modifier les fichiers V1. Risque pour le rejeu.
2. Fichiers adjoints (`academic.json`, `references.json`, `run_specs/`).
3. Nouveau format global avec conversion.

## Décision
Option 2.

## Conséquences
- Un projet ancien s’ouvre sans migration.
- La cohérence entre fichiers doit être vérifiée (liens orphelins).
- L’obsolescence d’une analyse n’est détectable qu’avec un `RunSpec`.

## Condition de révision
Les liens entre fichiers deviennent une source récurrente de défauts.

## Précisions (révision 1.1)
- Le consentement IA et le niveau de confidentialité sont stockés dans `academic.json` ; le consentement est remis à faux à l’import.
- Un projet importé porte `origin.json` et n’est jamais rejoué par exécution de code.
- En desktop, un projet V1/V2 peut être ouvert sur place après choix explicite.
