# ADR-010 — Liste blanche pour tout envoi à une IA

- **Statut :** Accepté (révision 1.1, arbitragé en T30.4 ; défauts A-01..A-10 acceptés)
- **Liens :** C-02, A-07, T30.3, T32.5

## Contexte
La V1 autorise métadonnées et résultats. La V2 produit des résultats qui peuvent contenir des valeurs individuelles.

## Problème
Comment garantir qu’aucune microdonnée ne part ?

## Options
1. Faire confiance au contenu d’`AnalysisResult`.
2. Liste noire de champs. Tout nouveau champ passe par défaut.
3. Liste blanche par niveau de confidentialité.

## Décision
Option 3, avec consentement par projet et aperçu avant envoi. Le niveau par défaut est `METADATA_ONLY`.

## Conséquences
- Les noms de variables partent tout de même : l’interface le dit.
- Le texte libre de l’utilisateur part tel quel : l’interface le dit.
- La qualité du planner peut baisser ; elle est mesurée, pas compensée en élargissant en silence.

## Condition de révision
Besoin démontré d’un champ supplémentaire : ajout explicite et testé.

## Précisions (révision 1.1)
- La preuve porte sur les requêtes réellement émises, retours d’outils et erreurs compris (T32.6).
- Les valeurs témoins détectent des fuites ; elles ne démontrent pas leur absence.
