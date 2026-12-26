# ADR-011 — Gestionnaire de fournisseurs au-dessus de LLMProvider

- **Statut :** Accepté (révision 1.1, arbitragé en T30.4 ; défauts A-01..A-10 acceptés)
- **Liens :** T9, T17, Phase 37

## Contexte
`LLMProvider` (V1) est indépendant du fournisseur. Les utilisateurs veulent plusieurs fournisseurs, modèles et clés.

## Problème
Ajouter configuration, secours et routage sans changer le contrat.

## Options
1. Bibliothèque d’agrégation tierce. Dépendance large et mouvante.
2. Gestionnaire maison : quelques adaptateurs et un adaptateur « compatible OpenAI ».
3. Passer par un seul agrégateur distant. Dépendance à un service.

## Décision
Option 2. Secrets dans le trousseau système, ou fichier chiffré. Routage par tâche, secours explicite.

## Conséquences
- Chaque adaptateur est à maintenir et à tester.
- « Compatible » ne garantit ni les outils ni la sortie structurée : on les teste.
- En web, les URL personnalisées sont restreintes par l’administrateur.

## Condition de révision
La maintenance des adaptateurs dépasse le coût d’une bibliothèque tierce.

## Précisions (révision 1.1)
- Aucune capacité n’est déduite de la compatibilité « OpenAI » ni d’un nom de modèle.
- Statuts : non testé, vérifié, non pris en charge, non concluant ; sonde par modèle et URL, invalidée quand la configuration change.
- Validation locale de chaque réponse, même après vérification.
