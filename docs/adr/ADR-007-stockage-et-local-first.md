# ADR-007 — Stockage par fichiers et portée de la confidentialité

- **Statut :** Accepté (révision 1.1, arbitragé en T30.4 ; défauts A-01..A-10 acceptés)
- **Liens :** C-01, A-05, T32.1, T39.2

## Contexte
Les projets V1/V2 sont des dossiers. La V2 §2.2 affirme que les données ne quittent jamais la machine.

## Problème
En web, les données sont sur un serveur. Où stocker, et que promettre ?

## Options
1. Tout en base de données. Migration lourde des projets existants.
2. Fichiers pour les projets, SQLite pour les seuls comptes.
3. Base externe (PostgreSQL). Contraire à la frugalité.

## Décision
Option 2. La garantie devient : **les données ne quittent jamais l’instance StatForge** que l’utilisateur ou son institution exploite. Auto-hébergement uniquement.

## Conséquences
- Format V1 inchangé ; données V3 dans des fichiers ajoutés et versionnés.
- L’interface indique le lieu de stockage.
- L’administrateur du serveur peut techniquement lire les fichiers : à dire clairement. Pas de chiffrement des jeux de données en V3.

## Condition de révision
Service hébergé par StatForge, ou exigence de chiffrement au repos.

## Précisions (révision 1.1)
- Les accès V3 passent par des descripteurs de dossiers, sans suivre de lien (spec §7.1).
- Limite acceptée : les fonctions V1/V2 recevant un `Path` ne sont pas protégées contre une substitution concurrente.
- Modèle de menace : un attaquant disposant du compte de service ou de root est hors champ.
