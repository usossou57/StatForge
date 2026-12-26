# Backlog post-V3 (améliorations / fonctionnalités futures)

Ce fichier liste les idées et fonctionnalités à considérer **après** la finalisation de la spec V3 / livraison V3.
Les éléments ici ne sont pas engagés dans le périmètre V3.

## Données

- [ ] **Importer plusieurs bases de données dans un même projet/session**  
  Objectif : permettre de charger 2+ jeux de données (CSV/Excel/etc.) sans écraser le dataset courant.  
  Cas d’usage : préparer une **fusion/jointure** de bases, comparer des sources, enrichir un dataset.  
  Notes : prévoir la gestion des noms de datasets, dictionnaires associés, conflits de colonnes, et un flux UI explicite (liste des datasets importés).

- [ ] **Fusion / jointure de bases de données** (dépend de l’import multiple)  
  Types possibles : inner/left/right/full join, concaténation.  
  Prérequis : clés de jointure, contrôle des doublons, traçabilité dans le journal des transformations.
