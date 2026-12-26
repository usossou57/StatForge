# ADR-012 — Profil local en desktop, comptes locaux en web

- **Statut :** Accepté (révision 1.1, arbitragé en T30.4 ; défauts A-01..A-10 acceptés)
- **Liens :** A-06, Phases 39–40

## Contexte
La V2 excluait le multi-utilisateur et le renvoyait à une spécification dédiée.

## Problème
Identifier les utilisateurs web sans dépendre d’un service externe.

## Options
1. OIDC seul (`st.login`). Exige un fournisseur d’identité.
2. Mots de passe locaux avec Argon2id, comptes créés par un administrateur.
3. Authentification déléguée au proxy.

## Décision
Option 2. Aucun compte requis en desktop.

## Conséquences
- Nous portons la responsabilité du hachage, des tentatives et des sessions.
- Pas de récupération par courriel : réinitialisation par l’administrateur.
- Rôles limités à utilisateur et administrateur.

## Condition de révision
Institution disposant d’un fournisseur d’identité : ajouter OIDC en V4.

## Précisions (révision 1.1)
- Volet Web, postérieur à `v3.0.0`. Rechargement = nouvelle connexion ; pas de cookie maison.
- Chaque page contrôle la session ; expiration et désactivation appliquées à l’interaction suivante.
- Décision conditionnée aux observations de T39.0.
- Premier administrateur : créé en ligne de commande, localement sur le serveur, sous le compte système du service, après contrôle du propriétaire et des droits (0700) du `data_root`. Aucun endpoint public ni écran de premier démarrage ne peut créer un administrateur (spec T39.4).
