# Spécification technique — StatForge (Statistical IDE), Extension V3

**Document de contexte pour génération de code assistée par agent (OpenCode) — complément des spécifications V1 et V2**

**Statut : version 1.1 (révision ciblée), référence proposée.** Elle devient la référence officielle après les arbitrages de la §1.6. Aucune tâche de code V3 ne démarre avant ces arbitrages et l’audit de la Phase 30. Modifications : voir `CHANGELOG-Spec-V3.md`.

## Sommaire

0. Comment utiliser ce document
1. Contexte, périmètre, contradictions et arbitrages
2. Règle architecturale et règles ajoutées
3. Contraintes techniques (héritées T1–T24 + nouvelles T25–T40)
4. Stack technique et dépendances par phase
5. Organisation du projet (arborescence cible V3)
6. Conventions de code
7. Contrats de données et interfaces nouveaux
8. Gabarit de tâche pour OpenCode
9. Guide d’implémentation par phase (phases 30 à 41)
10. Annexe — commandes utiles
11. Annexe — checklist de validation globale V3
12. Risques, dépendances et reports en V4

> **Numérotation** : les sections 0 à 11 portent le même numéro que leurs équivalents en V1 et V2. « V1 §7 » désigne la section 7 de la V1, « V3 §7 » celle de ce document. Documents associés : `Roadmap-StatForge-V3.md` et `docs/adr/ADR-006` à `ADR-013`.

---

## 0. Comment utiliser ce document

La V3 **prolonge** les V1 (phases 0 à 14) et V2 (phases 15 à 29). Elle ne les remplace pas : les trois fichiers restent ensemble dans le dépôt, sous `docs/specs/`.

**StatForge** est le nom du produit. Les identifiants de code existants (`app`, `statistical_ai`, `StatisticalIDEError`) **ne sont pas renommés**.

### 0.1 Pour toi (l’humain)

1. Lis la §1.6 et tranche les arbitrages. Reporte chaque décision dans l’ADR correspondante (statut « Proposé » → « Accepté »).
2. Demande à l’agent : « exécute T30.1 ».
3. Une session = **une tâche** = **un commit**.
   - Deux branches seulement : `main` (stable) et `dev` (travail courant ; garde ton nom actuel s’il diffère). Pas de branche par tâche.
   - L’agent travaille sur `dev`. Tu vérifies, **puis** tu commites (ou tu l’autorises à commiter).
   - `dev` est fusionnée dans `main` à la fin d’une phase validée ; les tags se posent sur `main`.
   - Si une tâche échoue, rien n’est commité : mets le travail de côté (`git stash`) ou abandonne-le avant la suivante.
4. Avant de cocher ⬜→✅ : `ruff`, `mypy`, `pytest` verts et critère « Validé si » constaté par toi.
5. Toute proposition de modifier un contrat V1 §7, V2 §7 ou V3 §7 est un **signal d’alerte**.

Les tâches marquées **(humain)** ne sont pas déléguées : décisions, documents institutionnels officiels, tests utilisateurs, tags.

### 0.2 Pour l’agent (OpenCode)

Contrairement au mode Qwen Chat des V1/V2, tu **lis le dépôt, écris le code et exécutes les tests**, une tâche à la fois.

**Avant chaque tâche :** lire la tâche (§9), les contrats cités (§7), les fichiers concernés du dépôt et `docs/v3-audit.md`.

**Tu dois t’arrêter et demander si :**

- un fichier, une signature ou un format décrit par une spécification **n’existe pas ou diffère** dans le dépôt ;
- la tâche exige de modifier un contrat ou une signature publique existante ;
- une dépendance non listée en §4 est nécessaire ;
- un arbitrage de la §1.6 non tranché bloque la tâche ;
- un test existant échoue avant ta modification.

**Interdits :** enchaîner plusieurs tâches sans validation ; réécrire un module de calcul ; affaiblir, supprimer ou `skip` un test pour le faire passer ; lire ou envoyer des données réelles d’utilisateur ; écrire une clé API dans le dépôt, les journaux ou les tests ; cocher une case de la table de suivi à la place de l’humain ; créer une branche, fusionner, pousser ou poser un tag sans demande explicite.

---

## 1. Contexte, périmètre, contradictions et arbitrages

### 1.1 État de départ

**Limite importante :** ce document est établi à partir des spécifications et d’une discussion, **pas à partir du dépôt**. « Déclaré réalisé » signifie « coché ✅ dans une table de suivi ». La Phase 30 le vérifie.

| Catégorie | Contenu | Statut |
|---|---|---|
| V1, phases 0–14 | Import CSV/XLSX/SAV, profiling, moteur (χ², t, ANOVA, OLS, logistique, MNLogit, Firth), `AnalysisResult`, rapports, diagnostics, IA, planner, agent, UI Streamlit, reproductibilité, sandbox | Déclaré réalisé, **non vérifié** |
| V2, phases 15–26 | Registre, Data Engine V2, EDA, inférence, GLM, mixtes, multivarié, survie, séries, panel, enquêtes, méta-analyse, causalité, ML, reporting étendu | Déclaré réalisé, **non vérifié** |
| V2, T27.1, T27.2, T27.4–T27.7 | Catalogue, schémas d’outils, corrections, UI V2 | Déclaré réalisé, **non vérifié** |
| **V2 à terminer** | **T27.3** (planner V2 + 40 questions), **T27.8** (tests + test utilisateur, jalon V2-RC) | ✅ — T27.3 validé (benchmark live 40q: 90% méthode, 100% succès) ; T27.8 validé |
| V2, phase 28 (T28.1–T28.4) | Bayésien, cartes de contrôle, plans d’expérience (optionnel) | ⬜ — voir arbitrage A-03 |
| **V2 phase 29, reportée en V3** | T29.1–T29.5 | Devient **T31.1–T31.5** |
| **Nouveau V3** | Six axes + architecture hybride, livrés en deux volets : **Desktop** puis **Web** (§9.2) | Phases 30, 32–41 |

### 1.2 Objectif de la V3

Faire de StatForge un **environnement académique de recherche quantitative**, de la donnée au document, utilisable en **desktop** (local, sans compte) et en **web auto-hébergé** (comptes, projets isolés), sur un **cœur métier unique**.

Contraintes inchangées : développeur solo, budget quasi nul, CPU-only, ~12 Go de RAM, Linux Mint, local-first, connexion Internet limitée.

Les six axes :

| Axe | Contenu | Phases |
|---|---|---|
| A. Interface académique | Navigation par projet, FR/EN, thèmes, comparaison de modèles | 33 |
| B. Academic Workspace | Projet de recherche, objectifs, hypothèses, résultats, interprétations | 34 |
| C. Academic Reporting Engine | Profils de normes, modèles de documents, traçabilité numérique, contrôles | 36 |
| D. AI Provider Manager | Fournisseurs, modèles, secrets, routage, confidentialité | 37 |
| E. Profils et comptes | Profil local, comptes web, isolation | 39, 40 |
| F. Références et assistant méthodologique | BibTeX/RIS/CSL-JSON, citations, recommandations justifiées | 35, 38 |

### 1.3 Périmètre : inclus, partiel, exclu

| Fonctionnalité | Décision |
|---|---|
| Les six axes ci-dessus | **Inclus** |
| Comparaison de modèles (UI sur `compare_models`), mode mémoire | **Inclus** (axes A, B, C) |
| Documentation contextuelle des méthodes | **Partiel** : extension de l’aide V2 (`MethodSpec`) |
| Zotero | **Partiel** : par fichiers exportés, pas d’API |
| Multi-utilisateurs | **Partiel** : comptes et isolation seulement |
| Collaboration, partage de projets, temps réel, SSO, annuaires, rôles fins | **V4** |
| Cloud géré par StatForge, synchronisation, paiement, mobile natif | **V4** |
| Questionnaires, import Kobo/ODK, sauts logiques | **V4** |
| Laboratoire de simulation, bibliothèque de visualisations avancées | **V4** |
| TMLE, contrôles synthétiques, modèles causaux structurels | **V4** |
| Deep learning, calcul distribué, GPU, marketplace de plugins | Exclu |
| Certification scientifique ou réglementaire d’un document | **Exclu** |

### 1.4 Traçabilité : orientations retenues → exigences

| Orientation de la discussion | Exigence V3 | Tâches |
|---|---|---|
| Identité académique | Le projet de recherche est l’objet central | T34.1–T34.5 |
| Distribution hybride | Une couche `app/services` unique, deux lanceurs | T32.2–T32.4, T40.1–T40.6 |
| « Priorité : all » | Les six axes sont livrés, mais **en séquence**, avec jalons publiables | §9.2 |
| Ne pas réécrire le moteur | Calculs appelés uniquement via le registre | T25, T32.4 |
| Conserver Streamlit | Refonte de navigation, pas de changement de framework | T33.1, ADR-008 |
| Pas de « norme africaine » unique | Profils par établissement, avec source et date de vérification | T36.1, T36.7 |
| Numéros issus du moteur | Références de valeurs, jamais de chiffres saisis par l’IA | T36.3, T38.4 |
| IA interchangeable, clés protégées | Provider Manager au-dessus de `LLMProvider` | T37.1–T37.7 |
| Comptes facultatifs en desktop | Profil local implicite | T39.1 |

### 1.5 Contradictions et points d’attention relevés dans V1/V2

| ID | Constat | Traitement V3 |
|---|---|---|
| **C-01** | V2 §2.2 : « les données ne quittent jamais la machine ». En web, elles sont téléversées sur un serveur. | Reformulation : « ne quittent jamais **l’instance StatForge** » (ADR-007, **A-05**) |
| **C-02** | V1 §2 autorise l’envoi d’`AnalysisResult` au LLM, mais la V2 y place des tables potentiellement **individuelles** (scores ACP, affectations de clusters, valeurs atypiques, courbes). `DataDictionary` contient aussi `levels`, `labels`, `source_path`. | Passerelle de confidentialité par **liste blanche** (ADR-010, T32.5) |
| **C-03** | La sandbox V1 n’autorise que pandas, numpy, scipy, statsmodels, matplotlib ; le code généré par la V2 importe d’autres bibliothèques (scikit-learn, lifelines…). | Vérifier en T30.3. Toute extension de liste blanche est une décision explicite, jamais automatique |
| **C-04** | La sandbox repose sur `resource` (Linux) ; une distribution desktop Windows ne l’aurait pas. | Linux seul en V3 (**A-04**) |
| **C-05** | V1 §0.2 et V2 §0.2 confient à Qwen un rôle d’orchestrateur, lui interdisent d’écrire le code, puis lui demandent de le livrer. | Résolu par V3 §0.2 |
| **C-06** | `register_method` attend une fonction retournant `AnalysisResult` ; `compare_models` retourne un `dict`, et T15.2 demande de l’enregistrer. | Vérifier en T30.2 l’implémentation réelle ; ne rien changer sans ADR |
| **C-07** | `AnalysisPlan.study_design` n’a que 4 valeurs et `outcome_variable` est obligatoire : ni descriptif, ni longitudinal, ni causal, ni non supervisé. | Contrat inchangé (T17) ; nouveau type `ResearchContext` (V3 §7.8) |
| **C-08** | Reporter la phase 29 laisse la V2 sans clôture (`v2.0.0`). | **A-01** |
| **C-09** | V2 renvoie « à la V3 » la collaboration, HIPAA, TMLE, contrôles synthétiques, facteurs de Bayes, plans D-optimaux, etc. La V3 retenue ne les couvre pas. | Reportés explicitement en V4 (§12.3) |
| **C-10** | La liste des packages R (V2 §4.1) omet `cmprsk`, `car`, `lmtest`, utilisés comme références ; le job CI-R (V2 §4.5) n’installe qu’un sous-ensemble. Cela fragilise le critère « CI verte avec R » de l’ex-phase 29. | Corrigé en T31.0 |
| **C-11** | V2 §9.0 : les lignes T27.5–T27.7 sont mal formées (colonne Statut fusionnée). | Correction documentaire en T30.1 |
| **C-12** | `replay_analysis` (V1) **exécute du code archivé**. En web, ou avec un projet importé d’un tiers, c’est un risque d’exécution arbitraire. | Signature inchangée ; bloqué pour tout projet importé dès T34.5 ; rejeu par le registre (T40.4, volet Desktop) ; jamais exposé en web |
| **C-13** | `import_sql` (V2) accepte une URL libre : sur un serveur partagé, `sqlite:///…` permettrait de lire des fichiers d’autrui. | Désactivé en mode web (T40.3) |

C-02, C-03, C-06, C-12 et C-13 sont déduits des spécifications : l’audit doit confirmer qu’ils existent dans le code.

### 1.6 Arbitrages demandés

| ID | Question | Recommandation (défaut proposé) | Bloque |
|---|---|---|---|
| **A-01** | Phase 29 : exécutée en début de V3 (tag `v2.0.0` avant toute nouveauté) ou fusionnée avec la stabilisation finale ? | **Début de V3.** Elle donne une référence de performance et de non-régression. | Phase 31 |
| **A-02** | T27.3 et T27.8 doivent-elles être terminées avant la V3 ? | **Oui** (porte G0) : la V3 s’appuie sur le planner. | Phase 30 → 31 |
| **A-03** | Phase 28 (optionnelle) ? | **Reporter en V4**, sauf demande réelle d’utilisateurs. | — |
| **A-04** | Desktop : Linux seul, ou Linux + Windows ? Paquet installable ? | **Linux seul**, installation par `uv tool install` + lanceur `.desktop`. Windows en V4. | T40.2 |
| **A-05** | Web : accepter que les données résident sur le serveur de l’instance ? | **Oui**, auto-hébergement uniquement. | Phases 39–40 |
| **A-06** | Authentification web : mots de passe locaux ou OIDC ? | **Mots de passe locaux** (fonctionne sans fournisseur externe). OIDC en V4. | T39.3 |
| **A-07** | Envoi à une IA distante : quel défaut ? | **Désactivé** ; consentement par projet ; niveau « métadonnées seules ». | T32.5 |
| **A-08** | Quel premier profil institutionnel ? | Un établissement dont tu peux obtenir le **guide officiel** (par exemple l’ENEAM). Sans guide : APA 7 et « personnalisé » seulement. | T36.7 |
| **A-09** | Interface anglaise dès la V3.0 ? | **Oui pour l’interface** ; messages du moteur et diagnostics restent en français (contrats V1). | T33.3 |
| **A-10** | Numérotation : `v3.0.0` livre-t-elle le Desktop seul, le Web suivant en `v3.1.0` ? | **Oui.** Le Web reste dans le périmètre V3, mais ne retient pas la livraison Desktop. | T41.6, T41.7 |

### 1.7 Informations manquantes (à ne pas supposer)

| Information | Où l’obtenir | Bloque |
|---|---|---|
| Version installée de Streamlit et version de Python | T30.1 | T33.1, T39.0 |
| Façon dont les adaptateurs LLM existants émettent leurs requêtes (SDK ou `httpx`, URL de base configurable) | T30.3 | T32.6 |
| Liste réelle des appels au LLM et des outils de l’agent | T30.3 | T32.5 |
| Capacités effectivement requises par le planner et l’agent (appels d’outils, sortie structurée) | T30.3 | T37.5 |
| Possibilité de transmettre un niveau de confidentialité au planner sans changer sa signature | T30.3 | T32.5 |
| Contenu des ADR-001 à 005 (non fournis : cohérence vérifiée seulement d’après leur description dans les specs V1/V2) | T30.1 | — |

---

## 2. Règle architecturale et règles ajoutées

### 2.1 Rappel — à coller dans CHAQUE session (identique à la V1 §2)

```
L'IA PROPOSE  →  LE MOTEUR CALCULE  →  LE VALIDATEUR CONTRÔLE  →  L'UTILISATEUR DÉCIDE
```

Toutes les règles dérivées des V1 §2 et V2 §2.2 restent en vigueur.

### 2.2 Architecture en couches

```
Lanceurs        app/deployment  (desktop | serve | admin)
Présentation    app/ui          (Streamlit : aucun calcul, aucune règle métier)
Services        app/services    (cas d'usage ; seul point d'entrée de l'UI V3)
Domaine V3      app/academic · app/references · app/reports/academic · app/users · app/agent/providers
Socle V1/V2     app/data · statistics · diagnostics · results · reproducibility · r_bridge · modules par famille
Transverse      app/core (contexte, stockage) · app/security
```

Les dépendances ne vont que **vers le bas**.

### 2.3 Règles ajoutées par la V3

- Le socle V1/V2 n’importe jamais `app.ui`, `app.services`, `app.academic`, `app.users` ni `app.deployment`.
- `app/academic`, `app/references`, `app/reports/academic` n’importent jamais `app.agent.*` ni `streamlit`. L’IA est **injectée** par les services.
- `app/services` n’importe jamais `streamlit`.
- **Un seul chemin de calcul** : UI → service → `get_method(method_id)` (registre V2).
- **Tout chiffre d’un document provient d’un `AnalysisResult`** par référence. Un texte proposé par l’IA ne contient aucun chiffre libre.
- **Un seul chemin vers une IA** : service → passerelle de confidentialité → `LLMProvider`.
- Une fonctionnalité sans IA ne doit jamais en exiger une : StatForge reste complet **hors ligne et sans clé**.
- Aucun profil de normes n’est présenté comme officiel sans source documentaire et date de vérification.

---

## 3. Contraintes techniques

### 3.1 Contraintes héritées (inchangées)

T1–T15 (V1 §3) et T16–T24 (V2 §3.2) restent en vigueur. En particulier : T1, T3, T4, T5, T9, T12, T13, T14, T15, T16, T17, T18, T19, T22, T23.

**Interprétation de T4 et T10 en V3 :** l’application reste un monolithe modulaire. Le serveur web est un mode de lancement, pas un second produit. La persistance serveur utilise `sqlite3` (stdlib) et des fichiers.

### 3.2 Nouvelles contraintes V3 (à coller dans CHAQUE session)

| # | Contrainte | Directive pour le code |
|---|---|---|
| T25 | Calcul via le registre | L’UI et les services n’appellent jamais une fonction statistique directement. |
| T26 | Extension sans rupture | Nouvelles données dans de **nouveaux fichiers** ou de nouveaux types ; les formats V1/V2 restent lisibles. |
| T27 | Formats versionnés | Tout JSON persisté par la V3 porte `schema_version`. Version inconnue plus récente → erreur claire, aucune écriture. |
| T28 | Écriture atomique | Fichier temporaire dans le même dossier puis `os.replace`. |
| T29 | Accès fichiers confinés | Les lectures et écritures V3 passent par les descripteurs de `StoragePaths`/`SafeDir` (§7.1), sans suivre de lien et sans séquence « vérifier puis utiliser ». Seule racine hors `data_root` : un projet existant choisi explicitement en desktop. |
| T30 | Aucun état global d’utilisateur | Pas de variable de module mutable liée à un utilisateur ; pas de `st.cache_data`/`st.cache_resource` sur des données utilisateur ; aucune clé API dans `os.environ`. |
| T31 | Secrets | Jamais en clair sur disque, dans un journal, un message d’erreur, un export ou un `repr`. |
| T32 | Confidentialité IA | Liste blanche de champs ; ce qui n’est pas listé n’est pas envoyé. |
| T33 | Pas de réseau implicite | Aucun appel sans action explicite de l’utilisateur. Aucune télémétrie, police ou ressource distante. |
| T34 | Hors ligne | Toute la suite de tests passe sans réseau et sans clé. |
| T35 | Dépendances en extras | `academic`, `secrets`, `web`, `desktop` ; imports paresseux (T18, T19). |
| T36 | Frugalité | Pas d’ORM, de framework frontend, de file de messages ni de service externe. |
| T37 | Concurrence bornée | En web, nombre de calculs lourds simultanés limité (défaut : 1). |
| T38 | Sécurité réseau | Desktop : écoute sur `127.0.0.1` uniquement. Web hors localhost : HTTPS par proxy inverse obligatoire. |
| T39 | Aucun code importé exécuté | Un projet ou une référence importée est une **donnée**, jamais du code. |
| T40 | Messages | Tout nouveau texte d’interface passe par `t("clé")` ; français = langue source. |

---

## 4. Stack technique et dépendances par phase

### 4.1 Prérequis

Ceux des V1 §4.1 et V2 §4.1. En plus, pour le mode web seulement : un proxy inverse (Caddy recommandé) si l’instance est accessible hors de la machine.

### 4.2 Extras V3

*Vérifier l’API et la version installées avant de coder (`uv run python -c "import X; help(X)"`). Les noms d’API externes cités ici sont indicatifs.*

| Extra | Paquets | Usage | Phase |
|---|---|---|---|
| `academic` | `citeproc-py`, `bibtexparser`, `rispy` | Citations CSL, BibTeX, RIS | 35 |
| `secrets` | `keyring`, `cryptography` | Trousseau système ou fichier chiffré | 37 |
| `web` | `argon2-cffi` | Hachage des mots de passe | 39 |
| `desktop` | `pywebview` (**optionnel**, après essai T40.2) | Fenêtre native | 40 |

| Phase | Commande |
|---|---|
| 30–34, 36, 38, 41 | *(aucune nouvelle dépendance)* |
| 35 | `uv add --optional academic citeproc-py bibtexparser rispy` |
| 37 | `uv add --optional secrets keyring cryptography` |
| 39 | `uv add --optional web argon2-cffi` |
| 40 | `uv add --optional desktop pywebview` *(uniquement si l’essai est concluant)* |

Les exports Word, LaTeX et PDF réutilisent l’extra `reporting` de la V2.

**Volet Web, développement seulement :** les tests multi-sessions et de rechargement demandent un vrai navigateur. Si T39.0 le confirme : `uv add --dev playwright` puis `uv run playwright install chromium` (téléchargement volumineux). Sinon, protocole manuel écrit dans `docs/web-test-protocol.md`. Le volet Desktop n’en dépend pas.

**Points de vigilance vérifiés (décembre 2026) :**

- `citeproc-py` annonce ne réussir qu’environ 60 % de la suite de tests CSL (https://pypi.org/project/citeproc-py/0.12.0/). Un style n’est proposé comme « vérifié » qu’après réussite de nos tests de référence.
- Streamlit fournit une connexion **OIDC** (`st.login`), pas une gestion de mots de passe locaux ; d’où T39.3.
- La compatibilité « format OpenAI » varie selon les fournisseurs : chaque adaptateur est testé séparément et aucune capacité n’est déduite du nom d’un modèle.

---

## 5. Organisation du projet (arborescence cible V3)

*Ajouts aux arborescences V1 §5 et V2 §5. Aucun module existant n’est déplacé ni renommé. Créer un dossier seulement à l’arrivée de sa première tâche.*

```
statistical-ai/
├── AGENTS.md                         # règles permanentes pour l'agent (T30.5)
├── app/
│   ├── core/                         # context.py, storage.py, io.py, i18n.py (32, 33)
│   ├── services/                     # projects, analyses, data, references, reports, providers, methodology
│   ├── academic/                     # models.py, store.py, templates.py, methodology.py
│   ├── references/                   # models.py, importers.py, citations.py, csl/
│   ├── reports/                      # modules V1/V2 inchangés
│   │   └── academic/                 # models.py, profiles/, templates/, builder.py,
│   │                                 # numbers.py, validators.py, renderers.py
│   ├── agent/
│   │   ├── privacy.py                # passerelle de confidentialité (32)
│   │   ├── drafting.py               # rédaction assistée (38)
│   │   ├── secret_store.py           # SecretStore (37)
│   │   └── providers/                # config.py, manager.py, openai_compatible.py
│   ├── users/                        # models.py, profiles.py, accounts.py, store.py
│   ├── deployment/                   # cli.py, desktop.py, web.py, limits.py
│   ├── locales/                      # fr.json, en.json
│   └── ui/                           # pages/, components/ ; streamlit_app.py reste le point d'entrée
├── tests/
│   └── test_core|services|academic|references|reports_academic|providers|users|deployment|privacy|compat/
└── docs/
    ├── specs/                        # V1, V2, V3, roadmap
    ├── adr/                          # ADR-006 … ADR-013
    ├── v3-audit.md
    └── install-desktop.md, install-server.md
```

**Disposition des données (`data_root`)** — défaut desktop : `~/.local/share/statforge/` :

```
data_root/
├── app.sqlite3                       # web uniquement : comptes et tentatives de connexion
└── users/<user_id>/
    ├── profile.json
    ├── providers.json                # configuration SANS secret
    └── projects/<project_id>/
        ├── analyses/ …               # format V1 inchangé
        ├── datasets/
        ├── academic.json
        ├── references.json
        ├── run_specs/<analysis_id>.json
        └── reports/
```

Un projet V1/V2 situé ailleurs est **ouvert sur place** (desktop) ou **copié** par import explicite ; jamais déplacé automatiquement.

---

## 6. Conventions de code (compléments)

Conventions V1 §6 et V2 §6 en vigueur.

- **Identifiants** : `user_id`, `project_id`, `reference_id`, `report_id` = `uuid4().hex`. Le profil desktop implicite est `user_id="local"`. `analysis_id` reste celui produit par `save_analysis` (V1).
- **Dates** : UTC, ISO 8601.
- **Modèles** : `dataclass` avec `to_json()` / `from_json()` et `schema_version` pour les objets persistés ; Pydantic pour les entrées non fiables (IA, import, formulaire web).
- **Diagnostics documentaires** : réutiliser `DiagnosticFinding` et `Severity` (contrat inchangé), codes préfixés `DOC_`.
- **Erreurs** : sous-classes de `StatisticalIDEError`, message français, sans chemin absolu ni secret en mode web.
- **Traductions** : clés `domaine.ecran.element` ; un test vérifie que `fr.json` et `en.json` ont les mêmes clés.
- **Migrations** : fonctions pures `migrate_<objet>_v1_to_v2(dict) -> dict`, testées sur un fichier figé ; sauvegarde `.bak` avant réécriture.
- **Commits** : un par tâche, `feat(academic): …`, avec l’ID de tâche dans le corps (§0.1).

---

## 7. Contrats de données et interfaces nouveaux

*(Contrats. L’agent ne les modifie pas sans validation explicite. Les contrats V1 §7 et V2 §7 restent figés. Les `...` sont à implémenter.)*

### 7.1 `app/core/context.py` et `app/core/storage.py`

```python
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class RuntimeContext:
    """Contexte d'exécution transmis à chaque service."""

    mode: Literal["desktop", "web"]
    user_id: str
    data_root: Path
    locale: str = "fr"


class SafeDir:
    """Dossier ouvert, manipulé par descripteur. Tout `name` est un seul composant."""

    def __enter__(self) -> "SafeDir": ...
    def __exit__(self, *exc: object) -> None: ...
    def open_dir(self, name: str, create: bool = False) -> "SafeDir": ...
    def open_read(self, name: str) -> BinaryIO: ...
    def write_atomic(self, name: str, data: bytes, mode: int = 0o600) -> None: ...
    def listdir(self) -> list[str]: ...
    def remove_file(self, name: str) -> None: ...
    def remove_tree(self, name: str) -> None: ...


class StoragePaths:
    """Point d'entrée unique vers les fichiers d'un utilisateur (T29)."""

    def __init__(self, ctx: RuntimeContext) -> None: ...
    def open_user(self) -> SafeDir: ...
    def open_project(self, project_id: str) -> SafeDir: ...
    def open_external_project(self, path: Path) -> SafeDir:
        """Desktop seulement : projet V1/V2 choisi explicitement. Refusé en web."""
        ...
    # Chemins réservés aux fonctions V1/V2 qui exigent un Path (voir limites ci-dessous).
    def user_dir(self) -> Path: ...
    def project_dir(self, project_id: str) -> Path: ...
    def verify_tree(self, project_id: str) -> None:
        """Refuse tout lien ou fichier spécial avant de transmettre un Path."""
        ...
```

```python
# app/core/io.py
def read_versioned_json(directory: SafeDir, name: str, supported_version: int) -> dict: ...
```

**Règles d’accès (Linux, A-04) :**

1. `data_root` est résolu **une fois** au démarrage, puis ouvert ; on descend composant par composant avec `os.open(..., dir_fd=…)` et `O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC`. `O_NOFOLLOW` seul ne protège que le dernier composant.
2. Aucun `exists()`, `is_symlink()` ou `resolve()` suivi d’une ouverture : on ouvre, puis on contrôle le **descripteur** avec `fstat` (fichier ordinaire, `st_nlink == 1`). Ouvrir avec `O_NONBLOCK` pour qu’un tube nommé ne bloque pas.
3. Écriture : fichier temporaire au nom aléatoire (`O_CREAT | O_EXCL`) dans le même dossier, `fsync`, `os.replace` avec `src_dir_fd`/`dst_dir_fd`, puis `fsync` du dossier.
4. Suppression : aucun lien suivi ; vérifier `shutil.rmtree.avoids_symlink_attacks` et le support de `dir_fd` dans la version de Python installée.
5. Archives : jamais `extractall` ; chaque membre est écrit par `SafeDir` ; entrées de type lien ou spéciales refusées.
6. Plateforme sans ces primitives : erreur au démarrage, pas de repli silencieux.

**Limites à ne pas masquer :** `save_analysis`, `replay_analysis`, le pont R et les bibliothèques qui reçoivent un `Path` ne sont **pas** protégés contre une substitution concurrente (TOCTOU). `verify_tree` réduit le risque sans le supprimer. La protection repose alors sur des dossiers 0700 appartenant au compte de service et sur le fait qu’aucun utilisateur web n’a d’accès direct au système de fichiers ni le droit de créer des liens. Un attaquant disposant du compte de service ou de root est hors du modèle de menace.

### 7.2 `app/services` — cas d’usage

Toute fonction publique reçoit `ctx: RuntimeContext` en premier argument. L’identité vient **du contexte**, jamais d’un paramètre fourni par le client.

```python
# app/services/analyses.py
@dataclass(frozen=True)
class RunSpec:
    """Description rejouable d'une exécution, sans code."""

    method_id: str
    params: dict
    dataset_hash: str
    transform_log_json: str | None
    schema_version: int = 1


def run_analysis(ctx: RuntimeContext, project_id: str, df: pd.DataFrame,
                 method_id: str, params: dict) -> tuple[str, AnalysisResult]:
    """Exécute via le registre, sauvegarde avec save_analysis (V1) et écrit le RunSpec.
    Retourne (analysis_id, result)."""
    ...

def load_result(ctx: RuntimeContext, project_id: str, analysis_id: str) -> dict: ...
def list_analyses(ctx: RuntimeContext, project_id: str) -> list[dict]: ...
def compare_analyses(ctx: RuntimeContext, project_id: str, analysis_ids: list[str]) -> dict: ...
```

`load_result` retourne le JSON archivé (dictionnaire) : la V1 ne définit pas `AnalysisResult.from_json` et ce contrat n’est pas modifié. `compare_analyses` s’appuie sur `compare_models` (V1) et refuse de comparer des méthodes de familles différentes, des variables réponses ou des effectifs différents.

### 7.3 `app/academic/models.py`

```python
DocumentType = Literal["analysis", "licence_thesis", "master_thesis",
                       "phd_thesis", "article", "study_report"]


@dataclass
class ResearchObjective:
    objective_id: str
    text: str
    kind: Literal["general", "specific"]
    parent_id: str | None = None


@dataclass
class Hypothesis:
    hypothesis_id: str
    text: str
    objective_id: str | None = None
    # Jugement de l'utilisateur uniquement, jamais déduit d'une p-value ni d'une IA.
    user_assessment: Literal["not_assessed", "supported", "not_supported", "inconclusive"] = "not_assessed"


@dataclass
class Interpretation:
    interpretation_id: str
    analysis_id: str
    kind: Literal["observed", "statistical", "scientific", "limitation"]
    text: str                                   # peut contenir des références {{n:...}}
    origin: Literal["user", "ai_draft"]
    validated_by_user: bool = False


@dataclass
class AnalysisLink:
    analysis_id: str
    objective_ids: list[str] = field(default_factory=list)
    hypothesis_ids: list[str] = field(default_factory=list)
    title: str | None = None
    included_in_report: bool = True
    order: int = 0


@dataclass
class AcademicProject:
    project_id: str
    title: str
    document_type: DocumentType
    abstract: str = ""
    keywords: list[str] = field(default_factory=list)
    authors: list[str] = field(default_factory=list)
    supervisor: str | None = None
    institution: str | None = None
    faculty: str | None = None
    discipline: str | None = None
    degree_level: str | None = None
    problem_statement: str = ""
    research_questions: list[str] = field(default_factory=list)
    objectives: list[ResearchObjective] = field(default_factory=list)
    hypotheses: list[Hypothesis] = field(default_factory=list)
    methodology_text: str = ""
    analyses: list[AnalysisLink] = field(default_factory=list)
    interpretations: list[Interpretation] = field(default_factory=list)
    profile_id: str | None = None
    template_id: str | None = None
    allow_remote_ai: bool = False
    privacy_level: str = "metadata_only"      # valeur de PrivacyLevel
    schema_version: int = 1
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def to_json(self) -> str: ...
    @classmethod
    def from_json(cls, json_str: str) -> "AcademicProject": ...
```

`academic.json` **complète** un projet V1/V2 ; il ne remplace ni son historique ni ses analyses.

### 7.4 `app/references`

```python
@dataclass
class Reference:
    reference_id: str
    cite_key: str                       # unique dans le projet
    csl: dict                           # élément au format CSL-JSON
    source_format: Literal["manual", "bibtex", "ris", "csl_json", "method_catalog"]
    method_ids: list[str] = field(default_factory=list)
    verified_by_user: bool = False


@dataclass(frozen=True)
class ImportReport:
    imported: int
    duplicates: list[str]
    rejected: list[dict]                # {"entry": ..., "reason": ...}


def import_references(text: str, fmt: Literal["bibtex", "ris", "csl_json"],
                      existing: list[Reference]) -> tuple[list[Reference], ImportReport]: ...
def export_references(refs: list[Reference], fmt: Literal["bibtex", "ris", "csl_json"]) -> str: ...


class CitationProcessor(Protocol):
    def cite(self, cite_keys: list[str], locator: str | None = None) -> str: ...
    def bibliography(self) -> list[str]: ...
```

Les références sont **saisies ou importées** ; aucune n’est générée par une IA.

### 7.5 `app/reports/academic/models.py`

```python
VerificationStatus = Literal["unverified", "verified", "user_defined"]


@dataclass(frozen=True)
class ProfileSource:
    title: str
    issuer: str
    url: str | None
    document_date: str | None
    verified_on: str | None
    verified_by: str | None


@dataclass(frozen=True)
class FormattingRules:
    decimal_separator: str = ","
    decimals_estimate: int = 3
    decimals_p: int = 3
    p_floor: float = 0.001
    significance_stars: bool = False
    require_confidence_intervals: bool = True
    table_caption_position: Literal["above", "below"] = "above"
    figure_caption_position: Literal["above", "below"] = "below"
    require_source_line: bool = True
    font_family: str | None = None
    font_size_pt: float | None = None
    line_spacing: float | None = None
    margins_cm: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class AcademicProfile:
    profile_id: str
    label_fr: str
    version: str
    status: VerificationStatus
    citation_style: str                     # identifiant de style CSL
    formatting: FormattingRules
    sources: tuple[ProfileSource, ...] = ()
    unsupported_rules: tuple[str, ...] = () # règles du guide non appliquées par StatForge


@dataclass(frozen=True)
class SectionSpec:
    section_id: str
    title_fr: str
    required: bool
    content_kind: Literal["free_text", "methods", "data_description", "results",
                          "diagnostics", "limitations", "bibliography", "appendix"]


@dataclass(frozen=True)
class DocumentTemplate:
    template_id: str
    label_fr: str
    document_type: str
    sections: tuple[SectionSpec, ...]


@dataclass
class ReportBlock:
    block_id: str
    section_id: str
    kind: Literal["paragraph", "table", "figure", "citation_list", "heading"]
    content: dict
    analysis_id: str | None = None
    origin: Literal["user", "engine", "ai_draft"] = "user"
    validated_by_user: bool = False


@dataclass
class AcademicReport:
    report_id: str
    project_id: str
    profile_id: str
    profile_version: str
    template_id: str
    blocks: list[ReportBlock] = field(default_factory=list)
    schema_version: int = 1
```

```python
# app/reports/academic/builder.py
def build_report(project: AcademicProject, results: dict[str, dict],
                 references: list[Reference], profile: AcademicProfile,
                 template: DocumentTemplate) -> AcademicReport: ...

# app/reports/academic/validators.py
def validate_report(report: AcademicReport, project: AcademicProject, results: dict[str, dict],
                    references: list[Reference], profile: AcademicProfile,
                    template: DocumentTemplate) -> list[DiagnosticFinding]: ...

# app/reports/academic/renderers.py
def render_report(report: AcademicReport, results: dict[str, dict], references: list[Reference],
                  profile: AcademicProfile, output_format: Literal["html", "docx", "latex", "pdf"],
                  path: Path) -> Path: ...
```

### 7.6 Traçabilité numérique (`app/reports/academic/numbers.py`)

Un texte ne contient pas la valeur, mais une **référence** :

```
{{n:<analysis_id>:<chemin>:<format>}}
exemple : {{n:a1b2:estimates/age:estimate}}
          {{n:a1b2:p_values/age:p}}
          {{n:a1b2:model_metrics/odds_ratios/age:estimate}}
```

Formats autorisés : `estimate`, `p`, `int`, `percent`. Le chemin utilise `/` car les noms de termes peuvent contenir des points.

```python
def resolve_number(results: dict[str, dict], analysis_id: str, path: str) -> float | int: ...
def format_number(value: float | int, fmt: str, rules: FormattingRules) -> str: ...
def render_text(text: str, results: dict[str, dict], rules: FormattingRules) -> str: ...
def find_free_numbers(text: str) -> list[str]:
    """Liste les nombres écrits en dehors d'une référence."""
    ...
```

Règle : un texte `ai_draft` avec un nombre libre est **rejeté**. Un texte `user` avec un nombre libre produit un avertissement. Exceptions listées dans le code et testées : années à 4 chiffres, niveau de confiance d’un IC (« IC à 95 % »), numéros de tableaux et figures.

### 7.7 IA : confidentialité, fournisseurs, secrets

```python
# app/agent/privacy.py
class PrivacyLevel(str, Enum):
    METADATA_ONLY = "metadata_only"        # noms/types de variables, sans modalités ni libellés de valeurs
    METADATA_AND_RESULTS = "metadata_and_results"   # + estimations globales autorisées
    FULL_DICTIONARY = "full_dictionary"    # + modalités et libellés (choix explicite)


def sanitize_dictionary(dd: DataDictionary, level: PrivacyLevel) -> dict: ...
def sanitize_result(result: dict, level: PrivacyLevel) -> dict: ...
def sanitize_tool_result(tool_name: str, result: object, level: PrivacyLevel) -> dict:
    """Outil inconnu : rien n'est transmis hormis son statut."""
    ...
def preview_payload(messages: list[dict[str, str]]) -> str: ...


class GuardedProvider:
    """Implémente LLMProvider (V1). Refuse un modèle distant sans consentement."""

    def __init__(self, inner: LLMProvider, is_local: bool, consent_granted: bool = False) -> None: ...
```

```python
# app/agent/providers/config.py
class TaskKind(str, Enum):
    PLANNING = "planning"
    METHODOLOGY = "methodology"
    EXPLANATION = "explanation"
    DRAFTING = "drafting"


ProviderKind = Literal["anthropic", "openai", "openai_compatible", "ollama"]


@dataclass(frozen=True)
class ProviderConfig:
    provider_id: str
    label: str
    kind: ProviderKind
    base_url: str | None
    secret_ref: str | None          # référence vers le SecretStore, jamais la clé
    is_local: bool = False


Capability = Literal["text", "tool_calling", "structured_output"]


@dataclass(frozen=True)
class CapabilityResult:
    status: Literal["untested", "verified", "unsupported", "inconclusive"] = "untested"
    tested_at: str | None = None
    detail: str = ""                 # sans contenu utilisateur ni secret


@dataclass(frozen=True)
class ModelConfig:
    model_id: str
    provider_id: str
    model_name: str
    capabilities: dict[str, CapabilityResult] = field(default_factory=dict)
    probe_fingerprint: str | None = None   # type, URL de base, modèle, version d'adaptateur


@dataclass
class RoutingConfig:
    default_model_id: str | None = None
    fallback_model_id: str | None = None
    per_task: dict[str, str] = field(default_factory=dict)
    schema_version: int = 1
```

```python
# app/agent/secret_store.py
class SecretStore(Protocol):
    def set(self, ref: str, value: str) -> None: ...
    def get(self, ref: str) -> str | None: ...
    def delete(self, ref: str) -> None: ...

# app/agent/providers/manager.py
class ProviderManager:
    def __init__(self, ctx: RuntimeContext, secrets: SecretStore) -> None: ...
    def add_provider(self, config: ProviderConfig, api_key: str | None) -> None: ...
    def remove_provider(self, provider_id: str) -> None: ...
    def add_model(self, model: ModelConfig) -> None: ...
    def test_connection(self, model_id: str) -> dict[str, CapabilityResult]: ...
    def get_llm(self, task: TaskKind) -> LLMProvider:
        """Retourne un LLMProvider (contrat V1) avec secours et journal d'usage."""
        ...
```

`GuardedProvider` (créé dans `privacy.py` en T32.5, complété en T37.5 par le secours et le journal) laisse la signature de `complete` inchangée. La signature V1 reçoit des chaînes libres : **la confidentialité s’applique donc à la construction des messages**, par les seules fonctions de `privacy.py`, et elle est prouvée **sur les octets réellement émis** (T32.6).

### 7.8 Assistant méthodologique (`app/academic/methodology.py`)

```python
@dataclass
class ResearchContext:
    question: str
    goal: Literal["describe", "compare", "associate", "predict", "causal", "forecast", "explore"]
    design: Literal["cross_sectional", "cohort", "case_control", "experimental",
                    "longitudinal", "time_series", "complex_survey", "unknown"]
    outcome: str | None = None
    predictors: list[str] = field(default_factory=list)
    paired_or_clustered: bool | None = None
    duration_variable: str | None = None
    event_variable: str | None = None
    survey_design: SurveyDesign | None = None


@dataclass(frozen=True)
class MethodRecommendation:
    method_id: str
    rank: int
    reasons_fr: tuple[str, ...]
    assumptions_fr: tuple[str, ...]
    limitations_fr: tuple[str, ...]
    missing_information_fr: tuple[str, ...]
    rule_ids: tuple[str, ...]


def recommend_methods(context: ResearchContext, data_dictionary: DataDictionary,
                      available: list[MethodSpec]) -> list[MethodRecommendation]:
    """Règles déterministes. Fonctionne sans IA."""
    ...

def to_analysis_plan(context: ResearchContext, rec: MethodRecommendation) -> AnalysisPlan | None:
    """None si le cas ne peut pas être exprimé par le contrat V1 (voir C-07)."""
    ...
```

### 7.9 Utilisateurs (`app/users`)

```python
@dataclass
class UserProfile:
    user_id: str
    display_name: str = ""
    locale: str = "fr"
    theme: Literal["system", "light", "dark"] = "system"
    default_profile_id: str | None = None
    schema_version: int = 1


@dataclass(frozen=True)
class UserAccount:
    user_id: str
    username: str
    password_hash: str
    is_admin: bool = False
    disabled: bool = False


def create_account(store: "AccountStore", username: str, password: str, is_admin: bool = False) -> UserAccount: ...
def authenticate(store: "AccountStore", username: str, password: str) -> UserAccount | None: ...
def change_password(store: "AccountStore", user_id: str, old: str, new: str) -> None: ...
```

### 7.10 Erreurs et codes ajoutés

`StorageError`, `SchemaVersionError`, `ReferenceImportError`, `ReportValidationError`, `ProviderError`, `SecretStoreError`, `AuthenticationError`, `ConsentRequiredError`.

| Code | Sévérité | Détecte |
|---|---|---|
| `DOC_MISSING_SECTION` | PROBABLE_ISSUE | section obligatoire vide |
| `DOC_UNRESOLVED_NUMBER` | CERTAIN_ISSUE | référence numérique introuvable |
| `DOC_FREE_NUMBER` | WARNING | chiffre saisi hors référence |
| `DOC_UNKNOWN_CITATION` | CERTAIN_ISSUE | clé citée absente |
| `DOC_UNCITED_REFERENCE` | INFORMATION | référence jamais citée |
| `DOC_MISSING_CI` | PROBABLE_ISSUE | IC exigé par le profil et absent |
| `DOC_MISSING_SOURCE_LINE` | WARNING | tableau ou figure sans source |
| `DOC_UNVALIDATED_AI_TEXT` | CERTAIN_ISSUE | texte IA non validé par l’utilisateur |
| `DOC_STALE_ANALYSIS` | PROBABLE_ISSUE | données ou transformations modifiées depuis l’analyse |
| `DOC_PROFILE_UNVERIFIED` | INFORMATION | profil non vérifié |

Un diagnostic documentaire **informe** ; l’utilisateur peut exporter après confirmation, sauf `DOC_UNRESOLVED_NUMBER` et `DOC_UNVALIDATED_AI_TEXT`, qui bloquent.

---

## 8. Gabarit de tâche pour OpenCode

`AGENTS.md` (créé en T30.5) contient en permanence : V1 §2 et §6, V3 §0.2, §2, §3, et l’emplacement des contrats. L’invite par tâche reste courte :

```
Exécute uniquement la tâche <ID> de docs/specs/Spec-Technique-StatForge-V3.md.

1. Lis la tâche, les contrats §7 qu'elle cite, les fichiers concernés et docs/v3-audit.md.
2. Annonce en quelques lignes : fichiers à créer/modifier, tests, écarts constatés avec la spec.
3. Si un cas d'arrêt du §0.2 se présente, arrête-toi et pose la question.
4. Écris les tests et le code, rien hors du périmètre de la tâche.
5. Exécute : uv run ruff check . ; uv run mypy app/ ; uv run pytest (avec -m "not web" pour le volet Desktop)
6. Rends compte : commandes exécutées, résultats réels, ce qui n'a pas été vérifié,
   et propose un message de commit. Reste sur la branche courante ; ne commite qu'à ma demande.
```

---

## 9. Guide d’implémentation par phase

### 9.0 Suivi d’avancement

*(Source de vérité. Mise à jour par l’humain.)*

| ID | Tâche (résumé) | Fichier principal | Statut |
|---|---|---|---|
| **G0** | **Porte d’entrée : tâches V2 restantes** | | |
| T27.3 | (V2) Planner V2 + 40 questions | app/planner/planner.py | ✅ |
| T27.8 | (V2) Tests + test utilisateur — jalon V2-RC (v1.3.0) | tests/test_agent/, tests/test_planner/ | ✅ |
| **30** | **Audit et cadrage** | | |
| T30.1 | Audit du dépôt | docs/v3-audit.md | ✅ |
| T30.2 | Tests de compatibilité des contrats et formats | tests/compat/ | ✅ |
| T30.3 | Audit sécurité : sandbox, rejeu, code généré, envois IA | docs/v3-audit.md | ✅ |
| T30.4 | Arbitrages et ADR-006 à 013 (humain) | docs/adr/ | ✅ |
| T30.5 | AGENTS.md | AGENTS.md | ✅ |
| **31** | **Reprise de la phase 29 (stabilisation V2)** | | |
| T31.0 | Environnement R de référence complet | .github/workflows/ci-r.yml | ✅ |
| T31.1 | (ex-T29.1) Benchmarks de performance | tests/benchmarks/performance/ | ✅ |
| T31.2 | (ex-T29.2) Audit des faux positifs | tests/test_diagnostics/ | ✅ |
| T31.3 | (ex-T29.3) Documentation générée | docs/, README.md | ✅ |
| T31.4 | (ex-T29.4) Tests utilisateurs V2 (humain) | — | ✅ |
| T31.5 | (ex-T29.5) Tag v2.0.0 (humain) | CHANGELOG.md | ✅ |
| **32** | **Fondations V3** | | |
| T32.1 | Contexte, stockage, écriture atomique | app/core/ | ✅ |
| T32.2 | Services projets et données | app/services/ | ⬜ |
| T32.3 | Service d’analyses + RunSpec | app/services/analyses.py | ⬜ |
| T32.4 | Brancher l’UI existante sur les services | app/ui/ | ⬜ |
| T32.5 | Passerelle de confidentialité IA | app/agent/privacy.py | ⬜ |
| T32.6 | Banc de contrôle des données sortantes | tests/privacy/ | ⬜ |
| **33** | **Interface académique** | | |
| T33.1 | Navigation multipage | app/ui/pages/ | ⬜ |
| T33.2 | Accueil | app/ui/pages/home.py | ⬜ |
| T33.3 | Internationalisation FR/EN | app/core/i18n.py | ⬜ |
| T33.4 | Thèmes clair/sombre | .streamlit/config.toml | ⬜ |
| T33.5 | Recherche de méthodes | app/ui/pages/analyses.py | ⬜ |
| T33.6 | Résultats et comparaison | app/ui/pages/results.py | ⬜ |
| T33.7 | Test d’utilisabilité (humain) | docs/ux-tests.md | ⬜ |
| **34** | **Academic Workspace** | | |
| T34.1 | Modèles et persistance | app/academic/ | ⬜ |
| T34.2 | Types de projets et assistant de création | app/academic/templates.py | ⬜ |
| T34.3 | Rattachement des analyses, obsolescence | app/services/projects.py | ⬜ |
| T34.4 | Objectifs, hypothèses, interprétations (UI) | app/ui/pages/project.py | ⬜ |
| T34.5 | Export, import, restauration de projet | app/services/projects.py | ⬜ |
| **35** | **Références** | | |
| T35.1 | Modèle et persistance | app/references/models.py | ⬜ |
| T35.2 | Import/export BibTeX, RIS, CSL-JSON | app/references/importers.py | ⬜ |
| T35.3 | Citations et bibliographie CSL | app/references/citations.py | ⬜ |
| T35.4 | Références des méthodes (vérifiées, humain) | app/references/method_refs.json | ⬜ |
| T35.5 | Interface des références | app/ui/pages/references.py | ⬜ |
| **36** | **Academic Reporting Engine** | | |
| T36.1 | Profils et modèles de documents | app/reports/academic/models.py | ⬜ |
| T36.2 | Traçabilité numérique | app/reports/academic/numbers.py | ⬜ |
| T36.3 | Construction du document | app/reports/academic/builder.py | ⬜ |
| T36.4 | Contrôles de conformité | app/reports/academic/validators.py | ⬜ |
| T36.5 | Rendus HTML, Word, LaTeX, PDF | app/reports/academic/renderers.py | ⬜ |
| T36.6 | Éditeur et prévisualisation | app/ui/pages/report.py | ⬜ |
| T36.7 | Premier profil institutionnel (humain + agent) | app/reports/academic/profiles/ | ⬜ |
| T36.8 | Documents de référence — jalon V3-alpha | tests/test_reports_academic/ | ⬜ |
| **37** | **AI Provider Manager** | | |
| T37.1 | Configuration et persistance | app/agent/providers/ | ⬜ |
| T37.2 | SecretStore | app/agent/secret_store.py | ⬜ |
| T37.3 | Adaptateurs | app/agent/providers/ | ⬜ |
| T37.4 | Test de connexion et capacités | app/agent/providers/manager.py | ⬜ |
| T37.5 | Routage, secours, journal d’usage | app/agent/providers/manager.py | ⬜ |
| T37.6 | Interface des fournisseurs | app/ui/pages/settings.py | ⬜ |
| T37.7 | Évaluation des modèles sur les 40 questions | scripts/eval_planner.py | ⬜ |
| **38** | **Assistant méthodologique et rédaction** | | |
| T38.1 | Règles de recommandation | app/academic/methodology.py | ⬜ |
| T38.2 | Passage au plan d’analyse | app/academic/methodology.py | ⬜ |
| T38.3 | Questionnaire guidé | app/ui/pages/assistant.py | ⬜ |
| T38.4 | Rédaction assistée traçable | app/agent/drafting.py | ⬜ |
| T38.5 | Aide à la formulation | app/agent/drafting.py | ⬜ |
| T38.6 | Jeu d’évaluation — jalon V3-beta | tests/test_academic/cases/ | ⬜ |
| **39** | **Profils et comptes** | | |
| T39.0 | Vérification Streamlit : sessions, rechargement (volet Web) | docs/web-session-findings.md | ⬜ |
| T39.1 | Profil et préférences | app/users/profiles.py | ⬜ |
| T39.2 | Magasin de comptes | app/users/store.py | ⬜ |
| T39.3 | Authentification | app/users/accounts.py | ⬜ |
| T39.4 | Administration | app/users/admin.py | ⬜ |
| T39.5 | Session et contrôle d’accès UI | app/ui/ | ⬜ |
| T39.6 | Tests d’isolation | tests/test_users/ | ⬜ |
| **40** | **Déploiement hybride** | | |
| T40.1 | Ligne de commande | app/deployment/cli.py | ⬜ |
| T40.2 | Desktop | app/deployment/desktop.py | ⬜ |
| T40.3 | Durcissement web | app/deployment/web.py | ⬜ |
| T40.4 | Rejeu sans exécution de code | app/services/analyses.py | ⬜ |
| T40.5 | Limites de concurrence et quotas | app/deployment/limits.py | ⬜ |
| T40.6 | Installation et sauvegarde | docs/install-*.md | ⬜ |
| T40.7 | Parité desktop/web — jalon v3.1.0-rc.1 | tests/test_deployment/ | ⬜ |
| **41** | **Stabilisation V3** | | |
| T41.1 | Non-régression V1/V2 | tests/ | ⬜ |
| T41.2 | Revue sécurité et confidentialité | docs/security-review.md | ⬜ |
| T41.3 | Performance desktop et web | tests/benchmarks/performance/ | ⬜ |
| T41.4 | Documentation | docs/, README.md | ⬜ |
| T41.5 | Tests utilisateurs V3 (humain) | — | ⬜ |
| T41.6 | Tag v3.0.0 Desktop (humain) | CHANGELOG.md | ⬜ |
| T41.7 | Stabilisation Web et tag v3.1.0 | docs/security-review-web.md | ⬜ |

### 9.1 Définition de Done commune

1. Fonction(s) typée(s), docstring française, contrats §7 respectés.
2. Tests : nominal, cas limite, cas d’erreur ; sans réseau ni clé (T34).
3. `uv run ruff check .`, `uv run mypy app/`, `uv run pytest` verts.
4. Aucune signature publique V1/V2 modifiée ; `tests/compat/` vert.
5. Textes d’interface en `fr.json` et `en.json` (à partir de T33.3).
6. Aucune donnée, clé ou chemin sensible dans les journaux.
7. Critère « Validé si » constaté par l’humain.

Toute **nouvelle méthode statistique** (aucune n’est prévue) suivrait en plus V2 §9.1.

### 9.2 Volets de livraison et jalons

| Volet | Tâches, dans l’ordre |
|---|---|
| **Commun et Desktop** | G0, phases 30 à 38, T39.1, T40.1, T40.2, T40.4, T41.1 à T41.6 |
| **Web** (après `v3.0.0`) | T39.0, T39.2 à T39.6, T40.3, T40.5 à T40.7, T41.7 |

| Jalon | Après | Tag | Ce qui est publiable |
|---|---|---|---|
| V2-RC | G0 | v1.3.0 | V2 complète (hors stabilisation) |
| V2.0.0 | Phase 31 | v2.0.0 | V2 stabilisée |
| V3-alpha | Phase 36 | v2.1.0 | Desktop : interface, projets, références, documents |
| V3-beta | Phase 38 | v2.2.0 | + fournisseurs IA, assistant méthodologique |
| V3-RC Desktop | T40.1, T40.2, T40.4 | v2.3.0 | Desktop installable |
| **V3.0.0** | T41.6 | v3.0.0 | **Desktop stable** |
| V3.1-RC | T40.7 | v3.1.0-rc.1 | Web auto-hébergé, essais restreints |
| **V3.1.0** | T41.7 | v3.1.0 | **Web stable** |

**Règles de séparation :**

- Aucun critère Desktop n’exige l’extra `web`, un serveur, un proxy, une authentification ou un test navigateur.
- La CI a deux jobs : `desktop` (bloquant pour tous les tags) et `web` (marqueur `pytest -m web`, bloquant à partir de `v3.1.0-rc.1`).
- Restent **bloquants pour le Desktop**, car le code est partagé : confinement des fichiers (T32.1), confidentialité (T32.5, T32.6), absence d’état global utilisateur (T30), projets importés non exécutés (T34.5, T40.4).
- `v3.0.0` n’expose ni `statforge serve` ni `statforge admin`.

**Critères Desktop (`v3.0.0`)** : installation sur machine propre ; fonctionnement réseau coupé ; écoute `127.0.0.1` seule ; import → analyse → document sans IA ; sauvegarde et restauration d’un projet.

**Critères Web (`v3.1.0`)** : tous les critères Desktop restent verts ; T39.6 ; sessions concurrentes et rechargement testés dans un navigateur ; T40.3 ; parité (T40.7) ; restauration d’une sauvegarde serveur.

Aucune personne extérieure aux essais n’utilise le mode web avant T41.7.

---

### Phase 30 — Audit et cadrage

**Objectif :** établir l’état réel du dépôt. **Aucune modification de `app/`.** **Dépend de :** G0.

**T30.1 — Audit du dépôt**
- Fichiers : `docs/v3-audit.md` ; correction des lignes T27.5–T27.7 de la spec V2 (C-11).
- Exigences : ADR existantes (001 à 005) comparées aux ADR-006 à 013 ; version de Python ; arborescence réelle ; comparaison de chaque contrat V1 §7 et V2 §7 avec le code ; état de chaque phase (présent, partiel, absent) ; méthodes du registre ; résultats réels de `ruff`, `mypy`, `pytest` (nombre de tests, échecs, `skip`) ; extras installables ; disponibilité de R ; version de Streamlit ; fournisseurs LLM implémentés ; format réel des projets sauvegardés.
- Validé si : chaque affirmation cite un fichier ou une commande ; les écarts sont listés avec une proposition, sans correction.

**T30.2 — Tests de compatibilité**
- Fichiers : `tests/compat/test_signatures.py`, `test_project_format.py`, `tests/compat/fixtures/`.
- Dépend de : T30.1.
- Exigences : figer par `inspect` les signatures et champs des contrats V1 §7 et V2 §7 **tels qu’ils existent** ; figer les `method_id` enregistrés ; archiver un projet V1/V2 de démonstration (données synthétiques) et vérifier sa relecture et son rejeu.
- Validé si : les tests passent sur le code actuel et échouent si on renomme volontairement un champ.

**T30.3 — Audit sécurité et confidentialité**
- Fichiers : `docs/v3-audit.md` (section dédiée), `tests/compat/test_privacy_baseline.py`.
- Dépend de : T30.1.
- Exigences : vérifier C-02, C-03, C-06, C-12, C-13 ; avec un `LLMProvider` factice et un jeu contenant des **valeurs témoins**, enregistrer tout ce que le planner et l’agent envoient ; inventorier tous les appels à `complete`, tous les outils et leurs retours, et la couche HTTP de chaque adaptateur ; relever les capacités exigées du modèle ; vérifier comment `replay_analysis` exécute le code.
- Validé si : chaque point est classé « confirmé / infirmé / non applicable » avec preuve. Un test qui révèle une fuite est marqué `xfail` **avec la référence de la tâche qui le corrigera** (T32.5) ; c’est la seule exception autorisée à §0.2.

**T30.4 — Arbitrages et ADR (humain)**
- Exigences : trancher A-01 à A-10 ; passer ADR-006 à 013 en « Accepté » ou les corriger.

**T30.5 — AGENTS.md**
- Fichiers : `AGENTS.md`, `docs/specs/`.
- Exigences : contenu défini en §8 ; commandes du projet ; interdits du §0.2 ; marqueur `pytest` `web` déclaré et jobs CI `desktop` / `web` (§9.2), le job `web` restant inactif tant qu’il n’a aucun test.
- Validé si : une session neuve de l’agent peut citer les règles d’arrêt sans qu’on les lui colle.

**Validation de fin de phase :** audit relu, ADR tranchées, compat verte. Si l’audit révèle un écart majeur (phase déclarée faite mais absente), **la spec V3 est corrigée avant de continuer**.

---

### Phase 31 — Reprise de la phase 29 (stabilisation V2)

**Objectif :** fiabiliser, mesurer, documenter, tester. **Aucune nouvelle fonctionnalité.** **Dépend de :** Phase 30.

**T31.0 — Environnement R de référence** *(nouveau, C-10)*
- Fichiers : `.github/workflows/ci-r.yml`, `scripts/install_r_packages.R`.
- Exigences : une liste unique de tous les packages R réellement appelés par `app/r_bridge/scripts/` et `tests/benchmarks/*.R` (dont, à vérifier, `cmprsk`, `car`, `lmtest`, `MASS`).
- Validé si : le job CI-R installe la liste et s’exécute sans `skip` dû à un package absent.

**T31.1 — Benchmarks de performance** *(ex-T29.1)*
- Fichiers : `tests/benchmarks/performance/`.
- Exigences : temps et pic mémoire pour 100 000 et 1 000 000 de lignes sur les méthodes principales de chaque famille ; données synthétiques à graine fixe ; résultats en JSON avec description de la machine ; si une méthode dépasse 4 Go (T22), ajouter l’échantillonnage manquant avec avertissement.
- Tests : marqués `slow`.
- Validé si : limites consignées dans la documentation.

**T31.2 — Audit des faux positifs** *(ex-T29.2)*
- Fichiers : `tests/test_diagnostics/test_false_positives.py`, `tests/fixtures/clean/`.
- Exigences : tous les diagnostics V2 sur **10 jeux « propres »** ; chaque faux positif → correctif de seuil documenté avec source, ou rétrogradation de sévérité.
- Validé si : chaque diagnostic garde son cas positif et passe les 10 jeux.

**T31.3 — Documentation** *(ex-T29.3)*
- Fichiers : `scripts/generate_method_docs.py`, `docs/methods.md`, `README.md`, `CHANGELOG.md`.
- Exigences : `docs/methods.md` généré depuis `list_methods()` (méthode, famille, hypothèses, références Python et R, extra) ; installation par extras ; limites connues ; périmètre exclu.
- Validé si : un test compare le fichier généré au registre.

**T31.4 — Tests utilisateurs V2 (humain)** *(ex-T29.4)*
- Exigences : 5 à 15 testeurs, formulaire structuré, backlog GitHub Issues priorisé.
- Validé si : ≥ 5 testeurs terminent une analyse de leur choix sans aide.

**T31.5 — Tag v2.0.0 (humain)** *(ex-T29.5)*

**Validation de fin de phase :** CI verte avec et sans R, `docs/methods.md` généré, rapport de validation contre R à jour pour toutes les méthodes, aucun défaut bloquant ouvert.

---

### Phase 32 — Fondations V3

**Objectif :** créer la couche de services sans changer le comportement visible. **Dépend de :** v2.0.0.

**T32.1 — Contexte et stockage**
- Fichiers : `app/core/context.py`, `storage.py`, `io.py`, `app/errors.py` (ajouts).
- Exigences : §7.1 et ses six règles ; `project_id` validé (hexadécimal, 32 caractères) ; noms contenant `/`, `..`, octet nul ou vides refusés ; permissions 0700 et 0600.
- Tests : lien symbolique en composant intermédiaire et final ; dossier remplacé par un lien **entre deux étapes** (point d’injection déterministe, plus boucle concurrente marquée `slow`) ; lien physique ; tube nommé ; interruption d’écriture ; version de schéma inconnue ; `open_external_project` refusé en web.
- Validé si : un fichier témoin placé hors de la racine n’est jamais lu, modifié ni supprimé, et aucun test n’écrit hors du dossier temporaire.

**T32.2 — Services projets et données**
- Fichiers : `app/services/projects.py`, `data.py`.
- Dépend de : T32.1.
- Exigences : créer, lister, ouvrir, supprimer (avec confirmation explicite) un projet ; importer un jeu via les importeurs existants ; appliquer les transformations existantes et conserver le `TransformLog`. Les données importées sont copiées dans `datasets/` avec leur empreinte.
- Tests : cycle complet ; deux `user_id` ne voient pas leurs projets respectifs.
- Validé si : les services s’utilisent depuis un script sans Streamlit.

**T32.3 — Service d’analyses**
- Fichiers : `app/services/analyses.py`, `app/results/archive.py` (nouveau).
- Dépend de : T32.2.
- Exigences : §7.2 ; `params` validés contre la signature de la méthode ; paramètres inconnus refusés ; `RunSpec` écrit à côté, format V1 inchangé ; `result_from_archive(data: dict) -> AnalysisResult` dans `app/results/archive.py` pour alimenter les tableaux de publication V2, sans modifier `AnalysisResult` ; une analyse ancienne sans `RunSpec` reste lisible.
- Tests : une méthode par famille disponible ; aller-retour `to_json` → `result_from_archive` ; projet V1 de `tests/compat/`.
- Validé si : résultats identiques à l’appel direct du registre.

**T32.4 — UI branchée sur les services**
- Fichiers : `app/ui/`.
- Dépend de : T32.3.
- Exigences : retirer de l’UI les appels directs au calcul et à la persistance ; aucun changement visuel voulu.
- Tests : test d’architecture (AST) : `app/ui` n’importe aucun module de calcul ; `app/services` n’importe pas `streamlit`.
- Validé si : le scénario manuel V2 (import → analyse → export) fonctionne à l’identique.

**T32.5 — Passerelle de confidentialité**
- Fichiers : `app/agent/privacy.py` ; `planner.py` et `orchestrator.py` (construction des messages et des retours d’outils seulement).
- Dépend de : T30.3.
- Exigences : §7.7 ; listes blanches explicites. `METADATA_ONLY` : noms, types, `semantic_type`, nombre de lignes. Jamais envoyés, quel que soit le niveau : lignes, scores, affectations, valeurs atypiques individuelles, `source_path`, `file_hash`, `generated_code`, `execution_log`. Les tables de `model_metrics` sont **exclues par défaut**, admises seulement par une liste nommée de tables agrégées. Retours d’outils filtrés par `sanitize_tool_result` ; erreurs transmises sous forme de type et de code, jamais le message brut. `GuardedProvider` minimal : modèle distant refusé (`ConsentRequiredError`) sans consentement, transmis à sa construction et non persisté avant T34.1. Tant qu’aucune voie compatible ne permet de choisir le niveau, c’est `METADATA_ONLY`. Aperçu exact avant envoi ; le texte libre de l’utilisateur est signalé comme envoyé tel quel.
- Changement de comportement assumé (A-07) : un utilisateur V2 d’une IA distante devra désormais consentir.
- Tests : unitaires sur chaque fonction ; signatures publiques inchangées ; les `xfail` de T30.3 passent.
- Validé si : le planner reste à ≥ 75 % sur les 40 questions au niveau par défaut. Sinon, le signaler : ne pas élargir silencieusement.

**T32.6 — Contrôle des données sortantes**
- Fichiers : `tests/privacy/harness.py`, `test_egress.py`.
- Dépend de : T32.5.
- Exigences : capturer le **corps et les en-têtes HTTP réellement émis**, par un serveur local factice (URL de base) ou, à défaut, par un transport de test ; ne pas se contenter d’un `LLMProvider` factice. Parcours couverts : planner, agent sur plusieurs tours (retours d’outils, erreur d’outil, nouvelle tentative), explication, chaque adaptateur. Jeu de données à valeurs témoins dans les cellules, modalités, libellés, chemin du fichier, nom de fichier et messages d’erreur. Recherche des témoins sous forme brute, échappée en JSON et formatée (arrondis). Toute connexion sortante vers une autre destination fait échouer le test. Un test d’architecture interdit tout appel à un fournisseur ou client HTTP LLM hors de `app/agent`.
- Les témoins contrôlent ce qui est testé ; ils ne prouvent pas l’absence de toute fuite. La liste blanche reste la garantie principale.
- Validé si : une fuite introduite volontairement est détectée. **Rejoué et étendu** en T37.3, T37.5, T38.3, T38.4 et T38.5.

---

### Phase 33 — Interface académique

**Objectif :** navigation organisée autour du projet. **Dépend de :** Phase 32. Streamlit est conservé (ADR-008).

**T33.1 — Navigation**
- Fichiers : `app/ui/streamlit_app.py`, `app/ui/pages/`, `app/ui/components/state.py`.
- Exigences : espaces Accueil, Projet, Données, Analyses, Assistant, Résultats, Références, Rapports, Paramètres (vérifier que l’API multipage de la version installée convient) ; les pages non encore livrées sont masquées ; le projet ouvert est affiché partout ; `st.session_state` accessible uniquement via `state.py`. Toutes les fonctions V2 (éditeur, journal, annuler/rétablir, navigateur, aide) restent accessibles.
- Tests : `streamlit.testing.v1.AppTest` pour le rendu de chaque page sans exception.
- Validé si : une liste de contrôle des fonctions V2 est entièrement cochée.

**T33.2 — Accueil**
- Fichiers : `app/ui/pages/home.py`.
- Exigences : projets récents, dernières analyses, création et ouverture ; état vide explicite.

**T33.3 — Internationalisation**
- Fichiers : `app/core/i18n.py`, `app/locales/fr.json`, `en.json`.
- Exigences : `t(key: str, locale: str, **params) -> str` ; repli sur le français ; les `label_fr` du registre et les messages du moteur restent en français (A-09).
- Tests : parité des clés et des paramètres.

**T33.4 — Thèmes**
- Fichiers : `.streamlit/config.toml`.
- Exigences : utiliser le système de thèmes natif de la version installée ; pas de CSS injecté dépendant de la structure interne de Streamlit ; aucune police distante (T33) ; graphiques lisibles dans les deux thèmes, export toujours sur fond clair.

**T33.5 — Recherche de méthodes**
- Fichiers : `app/ui/pages/analyses.py`, `app/services/analyses.py`.
- Exigences : recherche insensible aux accents sur `method_id`, `label_fr`, famille ; filtre de compatibilité réutilisant `get_method_catalog` ; méthodes indisponibles grisées avec la commande d’installation.

**T33.6 — Résultats et comparaison**
- Fichiers : `app/ui/pages/results.py`.
- Exigences : liste, détail, diagnostics, code ; comparaison de 2 à 4 analyses via `compare_analyses` ; les critères non comparables sont refusés avec explication ; aucun « meilleur modèle » désigné automatiquement.

**T33.7 — Test d’utilisabilité (humain)**
- Exigences : 3 à 5 personnes, scénario import → analyse → comparaison.
- Validé si : ≥ 3 terminent sans aide. **Point de revue d’ADR-008** : documenter les blocages dus à Streamlit.

---

### Phase 34 — Academic Workspace

**Dépend de :** Phase 33.

**T34.1 — Modèles et persistance**
- Fichiers : `app/academic/models.py`, `store.py`.
- Exigences : §7.3, dont la persistance du consentement et du niveau de confidentialité ; écriture atomique ; identifiants uniques ; liens validés ; un projet sans `academic.json` s’ouvre normalement.
- Tests : aller-retour JSON, version inconnue, lien orphelin.

**T34.2 — Types de projets**
- Fichiers : `app/academic/templates.py`, UI de création.
- Exigences : les six `DocumentType`, chacun avec champs proposés ; aucun champ académique obligatoire pour « analysis ».

**T34.3 — Analyses du projet**
- Fichiers : `app/services/projects.py`.
- Exigences : rattacher, titrer, ordonner, exclure ; signaler une analyse **obsolète** quand l’empreinte des données ou le `TransformLog` diffère du `RunSpec` ; statut « inconnu » sans `RunSpec` ; jamais de recalcul automatique.
- Tests : transformation après analyse → obsolète.

**T34.4 — Objectifs, hypothèses, interprétations**
- Fichiers : `app/ui/pages/project.py`.
- Exigences : CRUD ; quatre types d’interprétation distincts à l’écran ; `user_assessment` modifiable par l’utilisateur seulement ; matrice objectifs ↔ analyses.

**T34.5 — Export, import, restauration**
- Fichiers : `app/services/projects.py`.
- Exigences : `export_project_bundle(ctx, project_id, include_data: bool) -> Path` (zip + manifeste avec empreintes) ; `import_project_bundle(ctx, path) -> str` crée un **nouveau** `project_id` ; refus des chemins sortants, liens, tailles décompressées excessives ; aucun secret, aucun code exécuté (T39) ; consentement IA **remis à faux** à l’import ; projet marqué importé (`origin.json`) et `replay_analysis` refusé pour lui ; avertir que `include_data=True` contient les données.
- Tests : aller-retour, archive malveillante, fichier altéré.
- Validé si : un projet restauré sur un dossier vierge retrouve analyses, historique et liens.

---

### Phase 35 — Références

**Dépend de :** T34.1. **Dépendances :** extra `academic`.

**T35.1 — Modèle et persistance**
- Fichiers : `app/references/models.py`, `app/services/references.py`.
- Exigences : §7.4 ; `cite_key` unique ; détection de doublons (DOI, sinon titre normalisé + année + premier auteur), sans fusion automatique.

**T35.2 — Import et export**
- Fichiers : `app/references/importers.py`.
- Exigences : BibTeX, RIS, CSL-JSON ; limite de taille ; entrées invalides rejetées une à une avec raison ; accents et noms composés préservés. Vérifier l’API de la version de `bibtexparser` installée.
- Tests : exports réels de Zotero, anonymisés ; aller-retour.

**T35.3 — Citations**
- Fichiers : `app/references/citations.py`, `app/references/csl/`.
- Exigences : `CitationProcessor` via `citeproc-py` ; styles APA 7 et Vancouver issus du dépôt officiel CSL, **embarqués** avec leur licence ; MLA seulement sur demande.
- Tests : sorties attendues **vérifiées à la main** pour livre, article, chapitre, thèse, rapport, page web, auteur institutionnel, 1, 2 et 21 auteurs.
- Validé si : tout cas en échec est corrigé ou inscrit dans les limites connues. Un style en échec sur un cas courant n’est pas marqué « vérifié ».

**T35.4 — Références des méthodes (humain)**
- Fichiers : `app/references/method_refs.json`.
- Exigences : associer des références aux `method_id` ; chaque entrée est vérifiée à la source par l’humain. **Aucune référence rédigée de mémoire par une IA.** Une méthode sans référence vérifiée n’en propose aucune.

**T35.5 — Interface**
- Fichiers : `app/ui/pages/references.py`.

---

### Phase 36 — Academic Reporting Engine

**Dépend de :** Phases 34 et 35. Réutilise `PublicationTable` et les exporteurs V2 **sans modifier leurs signatures**.

**T36.1 — Profils et modèles**
- Fichiers : `app/reports/academic/models.py`, `loader.py`, `profiles/apa7.json`, `custom.json`, `templates/*.json`.
- Exigences : §7.5 ; profils et modèles en **données**, validés par Pydantic ; six modèles de documents ; un profil `verified` sans source ni date est refusé ; profil utilisateur → `user_defined` ; version du profil consignée dans le rapport.

**T36.2 — Traçabilité numérique**
- Fichiers : `numbers.py`.
- Exigences : §7.6.
- Tests : clés contenant des points ou des crochets (`C(sexe)[T.M]`), `NaN`/`None`, p < 0,001, virgule décimale, valeurs négatives, nombres libres et exceptions.

**T36.3 — Construction**
- Fichiers : `builder.py`, `app/services/reports.py`.
- Dépend de : T36.1, T36.2.
- Exigences : assembler sections, tableaux (V2), figures régénérées depuis les données archivées du résultat, sections méthodes et logiciels à partir de `method`, `preprocessing`, `software_versions`, bibliographie ; texte méthodologique par **gabarits déterministes** ; reconstruction sans écraser les blocs édités par l’utilisateur. Pour la logistique, l’IC d’un odds ratio est l’exponentielle de l’IC du coefficient.
- Tests : chaque valeur de tableau comparée à `AnalysisResult`.
- Validé si : document complet produit **sans IA ni réseau**.

**T36.4 — Contrôles**
- Fichiers : `validators.py`.
- Exigences : tous les codes `DOC_*` (§7.10) ; numérotation continue des tableaux et figures ; appels de tableaux cohérents.
- Tests : un cas positif et un cas propre par code.

**T36.5 — Rendus**
- Fichiers : `renderers.py`.
- Exigences : un seul modèle intermédiaire (`AcademicReport`) pour les quatre formats ; contenu utilisateur échappé (HTML, LaTeX) ; PDF sans chargement de ressource distante ; Word avec styles de titres, légendes numérotées et table des matières à champ (indiquer à l’utilisateur de l’actualiser) ; règles de profil non applicables listées dans le compte rendu d’export.
- Tests : relecture `python-docx` ; injection HTML et LaTeX neutralisée ; compilation LaTeX en `skipif`.

**T36.6 — Éditeur et prévisualisation**
- Fichiers : `app/ui/pages/report.py`.
- Exigences : réordonner, éditer, insérer une valeur depuis une liste (jamais la retaper), prévisualiser, voir les diagnostics ; export selon §7.10. La mention « contrôle documentaire, pas une validation scientifique » est affichée.

**T36.7 — Profil institutionnel (humain + agent)**
- Exigences : l’humain fournit le guide officiel et sa source ; l’agent propose le JSON avec, pour chaque règle, la page du guide ; l’humain vérifie ; règles non applicables dans `unsupported_rules`. **Sans guide officiel, la tâche est reportée** (statut ⬜, elle ne bloque pas le jalon).
- NORCAMES/LSH (adoptées le 17 juillet 2016) concernent les **revues de lettres et sciences humaines**, pas tous les mémoires. Un profil dédié demande le texte officiel et probablement l’écriture d’un style CSL ; il n’est créé qu’à partir de ce texte.

**T36.8 — Documents de référence**
- Exigences : trois documents complets (mémoire, article, rapport d’étude) sur données synthétiques, comparés à une structure attendue ; relecture humaine dans Word et LibreOffice.
- Validé si : aucune valeur divergente. **Jalon V3-alpha.**

---

### Phase 37 — AI Provider Manager

**Dépend de :** T32.6. **Dépendances :** extra `secrets`.

**T37.1 — Configuration**
- Fichiers : `app/agent/providers/config.py`, `manager.py`, `app/services/providers.py`.
- Exigences : §7.7 ; `providers.json` sans secret ; configuration V1 existante reprise sans perte.

**T37.2 — Secrets**
- Fichiers : `app/agent/secret_store.py`.
- Exigences : `KeyringSecretStore` (desktop) ; `EncryptedFileSecretStore` (repli et web) avec chiffrement authentifié (Fernet), clé maîtresse dans un fichier 0600 **hors de `data_root`** ; si aucun stockage sûr n’est disponible, clé gardée en mémoire pour la session, avec avertissement ; la clé n’est jamais réaffichée.
- Tests : recherche d’une clé témoin dans tous les fichiers, journaux, exceptions et `repr`.

**T37.3 — Adaptateurs**
- Fichiers : `app/agent/providers/openai_compatible.py` ; adaptateurs existants réutilisés.
- Dépend de : T37.1.
- Exigences : natif pour Anthropic et Ollama ; OpenAI ; « compatible OpenAI » par URL de base pour les autres (Gemini, DeepSeek, Mistral, NVIDIA, OpenRouter, personnalisé), avec préréglages **datés et modifiables** ; `httpx` (déjà présent) ; « compatible » désigne un format de requête, **pas** des fonctionnalités équivalentes ; aucun paramètre facultatif envoyé à un modèle dont la capacité n’est pas vérifiée ; délai maximal ; 2 reprises au plus, uniquement sur erreurs transitoires ; HTTPS exigé sauf localhost ; aucune redirection suivie avec la clé.
- Tests : serveur factice : succès, 401, 429, 500, délai, JSON invalide, appel d’outil, sortie structurée, **paramètre accepté mais ignoré** ; bancs T32.6.

**T37.4 — Connexion et capacités**
- Exigences : les sondes n’envoient que des invites fixes **sans donnée utilisateur**, à la demande, avec le nombre d’appels annoncé. Liste des modèles si le fournisseur la donne, sinon saisie manuelle ; une liste ne prouve aucune capacité.
  - `text` : réponse non vide.
  - `tool_calling` : un appel d’outil factice revient avec le bon nom et des arguments valides, puis le retour d’outil est accepté. Aucun outil réel n’est exécuté.
  - `structured_output` : réponse conforme à un schéma imposé, validée localement, avec une invite qui n’aboutirait pas à ce format sans le schéma.
  - Statuts : `verified` (effet observé), `unsupported` (refus explicite ou paramètre ignoré), `inconclusive` (délai, quota, réponse ambiguë). Un HTTP 200 seul ne prouve rien : certaines couches de compatibilité ignorent des champs sans erreur.
  - Invalidation quand `probe_fingerprint` change ; nouvelle sonde proposée.
- Validé si : un serveur factice qui ignore le schéma ou les outils est classé `unsupported`.

**T37.5 — Routage et usage**
- Exigences : extension de `GuardedProvider` ; priorité : modèle de la tâche, puis défaut ; un modèle n’est éligible que si les capacités requises par la tâche (relevées en T30.3) sont `verified` ; **chaque réponse reste validée localement** (schéma, nom d’outil, arguments) ; secours seulement sur erreur transitoire, vers un modèle éligible, et **jamais d’un modèle local vers un modèle distant sans accord** ; aucune capacité → message clair et fonctionnement sans IA ; journal `usage.jsonl` (date, tâche, modèle, durée, tailles, statut) sans contenu ; jetons seulement si le fournisseur les communique, sinon « estimation ».
- Validé si : changer de modèle ne modifie aucun `AnalysisResult`.

**T37.6 — Interface**
- Fichiers : `app/ui/pages/settings.py`.
- Exigences : ajouter, tester, supprimer ; modèle par défaut et de secours ; routage ; indicateur permanent « local / distant » ; consentement par projet.

**T37.7 — Évaluation**
- Fichiers : `scripts/eval_planner.py`.
- Exigences : rejouer les 40 questions de T27.3 sur un modèle choisi ; lancement manuel (coût réseau) ; rapport daté. Affiche le nombre d’appels et demande confirmation.

---

### Phase 38 — Assistant méthodologique et rédaction assistée

**Dépend de :** Phases 36 et 37. Les tâches T38.1 à T38.3 fonctionnent **sans IA**.

**T38.1 — Règles de recommandation**
- Fichiers : `app/academic/methodology.py`, `methodology_rules.json`, `docs/methodology-rules.md`.
- Exigences : §7.8 ; table de décision déterministe, chaque règle avec identifiant et justification ; au minimum : type de réponse, nombre de groupes, appariement ou grappes, durée et censure, plan de sondage complexe (famille `survey` prioritaire), série temporelle. Ne recommander que des `method_id` du registre. Information décisive manquante → la demander, ne pas la supposer. Objectif causal → avertir des hypothèses d’identification, sans jamais juger leur plausibilité (T24). Plusieurs options avec limites ; aucune n’est choisie à la place de l’utilisateur.
- Tests : un cas par règle + cas contradictoires.

**T38.2 — Plan d’analyse**
- Exigences : `to_analysis_plan` ; table de correspondance explicite vers `study_design` ; cas non représentables → `None` et lancement manuel avec formulaire ; contrat V1 inchangé ; confirmation obligatoire (T14).

**T38.3 — Questionnaire guidé**
- Fichiers : `app/ui/pages/assistant.py`, `app/services/methodology.py`.
- Exigences : questions progressives ; la justification cite les règles déclenchées ; si une IA est configurée, elle peut **préremplir** ou reformuler, chaque champ restant à valider ; elle ne peut ni ajouter ni reclasser une méthode.

**T38.4 — Rédaction assistée**
- Fichiers : `app/agent/drafting.py`.
- Exigences : le modèle reçoit le résultat filtré et la **liste des références de valeurs disponibles** ; il produit des `ReportBlock` `ai_draft` utilisant `{{n:…}}` ; rejet si nombre libre ou référence inconnue (une seule nouvelle tentative) ; nombres écrits en toutes lettres signalés ; formulations causales signalées pour un devis observationnel (liste d’expressions, avertissement) ; validation humaine bloc par bloc avant export.
- Tests : modèle factice qui invente un chiffre → rejet.

**T38.5 — Aide à la formulation**
- Exigences : proposer des reformulations de problématique, objectifs et hypothèses, à accepter ou refuser ; signaler les informations manquantes ; aucune donnée ni référence inventée.

**T38.6 — Évaluation**
- Fichiers : `tests/test_academic/cases/`.
- Exigences : au moins 30 cas écrits par l’humain, idéalement relus par un enseignant.
- Validé si : la méthode attendue figure dans les 3 premières propositions pour ≥ 80 % des cas et **aucune** méthode interdite par le cas n’est proposée. **Jalon V3-beta.**

---

### Phase 39 — Profils et comptes

**Volet :** T39.1 appartient au Desktop (sans extra `web`, dépend de T32.1). T39.0 et T39.2 à T39.6 forment le volet Web, **après `v3.0.0`**. **Dépendances Web :** extra `web`. Jusqu’à T40.3, le mode web se teste avec un harnais local ; il n’est lancé pour personne.

**T39.0 — Vérification Streamlit** *(volet Web)*
- Fichiers : `docs/web-session-findings.md`, un prototype jetable hors de `app/`.
- Exigences : sur la version **installée**, observer : rechargement, deuxième onglet, deux navigateurs, coupure puis reprise du réseau, redémarrage du serveur, accès direct à l’URL d’une page, identifiant et expiration de session accessibles. Connu par la documentation : `st.session_state` est lié à la connexion WebSocket et un rechargement le réinitialise (https://docs.streamlit.io/en/stable/session_state_api.html). Tout le reste est à observer, pas à supposer. Déterminer si `AppTest` suffit ou si un navigateur automatisé est nécessaire.
- Validé si : chaque comportement est consigné avec la version. S’il empêche une connexion sûre, **arrêt** : nouvelle ADR (proxy authentifiant ou OIDC).

**T39.1 — Profil et préférences**
- Fichiers : `app/users/models.py`, `profiles.py`.
- Exigences : profil `local` créé automatiquement, sans mot de passe ; langue, thème, profil académique par défaut.

**T39.2 — Magasin de comptes**
- Fichiers : `app/users/store.py`.
- Exigences : `sqlite3`, requêtes paramétrées, schéma versionné, fichier 0600.

**T39.3 — Authentification**
- Fichiers : `app/users/accounts.py`.
- Exigences : §7.9 ; Argon2id avec les paramètres par défaut de la bibliothèque ; mot de passe ≥ 12 caractères ; message d’échec identique pour compte inconnu ou mauvais mot de passe ; temporisation après échecs répétés ; compte désactivable ; **aucune inscription libre**.

**T39.4 — Administration**
- Fichiers : `app/users/admin.py` (`python -m app.users.admin`).
- Exigences : créer, désactiver, réinitialiser ; mot de passe saisi sans écho, jamais en argument ; suppression d’un compte avec confirmation et sort des données explicite.
- **Premier administrateur :** créé uniquement en ligne de commande, localement sur le serveur (console ou SSH) : `python -m app.users.admin create <nom> --admin --data-root <chemin>`. La commande s’exécute sous le compte système du service. Avant toute écriture, elle contrôle que l’utilisateur effectif est propriétaire du `data_root` et que celui-ci n’est accessible ni au groupe ni aux autres (0700) ; sinon elle refuse, sans corriger les droits d’elle-même. Un `data_root` absent est créé en 0700 par ce même compte.
- **Aucune voie publique :** aucun endpoint, page, formulaire ni premier démarrage web ne crée un administrateur ou n’accorde ce rôle. Sans compte existant, l’interface web n’offre aucune création. La sous-commande `statforge admin` (T40.3) applique les mêmes contrôles.
- Tests : refus si propriétaire ou droits incorrects ; base vide → aucune page web ne permet de créer un compte ; test d’architecture : `app/ui` n’importe pas `app.users.admin` et n’appelle pas `create_account`.

**T39.5 — Session et accès**
- Fichiers : `app/ui/components/auth.py`.
- Dépend de : T39.0, T39.3.
- Exigences : **chaque page** vérifie la session (masquer le menu ne suffit pas) ; `RuntimeContext` construit côté serveur ; rechargement = nouvelle connexion (défaut retenu) ; expiration après inactivité, contrôlée à l’interaction suivante ; compte désactivé ou mot de passe réinitialisé → accès coupé à l’interaction suivante ; déconnexion et changement d’utilisateur vident tout l’état, fichiers téléversés compris ; aucun mécanisme de cookie maison.
- Tests : deux contextes de navigateur simultanés (A et B) ; deux onglets ; rechargement pendant une analyse ; accès direct à chaque page sans connexion ; A déconnecté puis B dans le même onglet.

**T39.6 — Isolation**
- Fichiers : `tests/test_users/test_isolation.py`.
- Exigences : pour chaque fonction de `app/services`, l’utilisateur B ne peut ni lire, ni lister, ni modifier, ni supprimer un objet de A, même avec son identifiant ; deux sessions simultanées ne partagent ni données, ni fournisseur, ni clé.
- Exigences complémentaires : mêmes contrôles sous accès **concurrents** ; téléchargements et secrets compris.
- Validé si : le test échoue lorsqu’une nouvelle fonction de service n’est pas couverte.

---

### Phase 40 — Déploiement hybride

**Dépendances par tâche** (et non par phase) : T40.1 → T32.4 ; T40.2 → T40.1 ; T40.4 → T32.3 et T34.5 ; T40.3, T40.5 à T40.7 → T39.6.

**T40.1 — Ligne de commande**
- Fichiers : `app/deployment/cli.py`, `pyproject.toml` (`[project.scripts]`).
- *(Desktop)* Exigences : `statforge desktop` ; `argparse` ; options `--data-root`, `--port` ; le mode est fixé au lancement, jamais modifiable depuis le navigateur. `serve` et `admin` sont ajoutés par T40.3.

**T40.2 — Desktop**
- Fichiers : `app/deployment/desktop.py`, lanceur `.desktop`, `docs/install-desktop.md`.
- *(Desktop)* Exigences : sauvegarde et restauration du `data_root` documentées ; écoute `127.0.0.1` (T38) ; statistiques d’usage de Streamlit désactivées ; ouverture du navigateur ; arrêt propre. **Essai borné** de `pywebview` sur Linux Mint ; adopté seulement si l’import de fichiers et les téléchargements fonctionnent ; sinon le navigateur reste la solution.
- Validé si : installation sur une machine propre en suivant la documentation ; fonctionnement réseau coupé.

**T40.3 — Durcissement web**
- *(Web)* Fichiers : `app/deployment/web.py`, `cli.py`, services concernés.
- Exigences : sous-commandes `serve` et `admin` ; `import_sql` désactivé (C-13) ; analyse XML sans entités externes ni accès réseau ; limite de téléversement ; protections CSRF/CORS de Streamlit actives ; erreurs sans chemins ni traces ; URL de fournisseur limitées à une **liste autorisée par l’administrateur** (anti-SSRF) ; aucun cache partagé de données (T30) ; graphiques créés par l’API objet de matplotlib, sans état global `pyplot` ; refus de démarrer en écoute publique sans option confirmant la présence d’un proxy HTTPS.
- Tests : un par interdiction.

**T40.4 — Rejeu sans code**
- Fichiers : `app/services/analyses.py`.
- Exigences : `replay_from_spec(ctx, project_id, analysis_id) -> dict` : rejoue via le registre à partir du `RunSpec` et compare avec tolérances ; `replay_analysis` V1 inchangée, **non accessible en web** ni sur un projet importé. Volet Desktop.
- Tests : un bundle contenant un code malveillant n’est jamais exécuté.

**T40.5 — Limites**
- Fichiers : `app/deployment/limits.py`.
- Exigences : sémaphore de calculs lourds (défaut 1) avec message d’attente ; taille maximale de jeu et quota disque par utilisateur configurables ; valeurs par défaut issues de T31.1.

**T40.6 — Installation et sauvegarde**
- Fichiers : `docs/install-server.md`, `scripts/backup.py`.
- Exigences : utilisateur système non privilégié, service systemd, proxy HTTPS, sauvegarde et **restauration testée**, clé maîtresse sauvegardée séparément, information sur le lieu de stockage des données. Pas de Docker obligatoire.

**T40.7 — Parité**
- Fichiers : `tests/test_deployment/`.
- Exigences : le même scénario donne des résultats identiques en desktop et en web.
- Validé si : installation serveur réalisée depuis la documentation, isolation revérifiée avec deux navigateurs. **Jalon V3.1-RC.**

---

### Phase 41 — Stabilisation V3

**Aucune nouvelle fonctionnalité.** T41.1 à T41.6 portent sur le **Desktop** ; T41.7 sur le **Web**.

**T41.1 — Non-régression** : toute la suite V1/V2/V3 du job `desktop`, avec et sans R, avec et sans extras ; l’application démarre avec le noyau seul.

**T41.2 — Sécurité et confidentialité (Desktop)** : C-01 à C-12 applicables, T29 à T33 et T39, bancs T32.6, clés témoins, dépendances auditées, défauts résiduels consignés. *La sandbox V1 limite des ressources ; elle n’est pas présentée comme une isolation de sécurité complète.*

**T41.3 — Performance (Desktop)** : benchmarks T31.1 rejoués ; aucune régression > 20 % non expliquée ; démarrage et mémoire au repos.

**T41.4 — Documentation** : utilisateur, installation desktop, limites, profils et leur statut de vérification.

**T41.5 — Tests utilisateurs (humain)** : 5 à 15 étudiants et chercheurs ; ≥ 5 produisent un chapitre de résultats sans aide.

**T41.6 — Tag v3.0.0 Desktop (humain)** : critères Desktop de §9.2 ; aucun défaut bloquant ; toute fonctionnalité non validée est retirée ou marquée expérimentale.

**T41.7 — Stabilisation Web et tag v3.1.0**
- Dépend de : T40.7, T41.6.
- Exigences : non-régression des deux jobs ; revue C-01, C-12, C-13, T37, T38, sessions et isolation ; 3 sessions simultanées sur la machine de référence ; documentation d’administration ; tag par l’humain.
- Validé si : critères Web de §9.2.

---

## 10. Annexe — Commandes utiles

```bash
uv sync --all-extras --dev
uv sync --dev                                   # noyau seul
uv run pytest -m "not slow"
uv run pytest tests/compat tests/test_users
uv run ruff check . && uv run ruff format --check .
uv run mypy app/
uv run statforge desktop                        # à partir de T40.1
uv run statforge serve --data-root /srv/statforge   # à partir de T40.3
uv run pytest -m "not web"                      # job desktop
uv run pytest -m web                            # job web
uv run python -m app.users.admin create <nom> --admin --data-root <chemin>   # à partir de T39.4
git tag v2.0.0 && git push --tags
```

---

## 11. Annexe — Checklist de validation globale V3

- [x] G0 : T27.3 et T27.8 validées (v1.3.0)
- [ ] Phase 30 : audit fait, arbitrages tranchés, tests de compatibilité verts
- [ ] Phase 31 : ex-phase 29 complète, **v2.0.0**
- [ ] Phase 32 : UI sans calcul direct ; tests de confinement ; aucune valeur témoin dans les requêtes émises
- [ ] Phase 33 : toutes les fonctions V2 accessibles ; FR/EN ; test d’utilisabilité
- [ ] Phase 34 : projet exporté puis restauré sans perte
- [ ] Phase 35 : styles APA 7 et Vancouver vérifiés sur cas de référence
- [ ] Phase 36 : documents produits sans IA, chiffres identiques aux résultats — **v2.1.0**
- [ ] Phase 37 : capacités vérifiées par sonde ; clés introuvables en clair ; aucun effet sur les calculs
- [ ] Phase 38 : ≥ 80 % sur le jeu méthodologique ; aucun chiffre inventé accepté — **v2.2.0**
- [ ] Desktop : T39.1, T40.1, T40.2, T40.4 — **v2.3.0**
- [ ] Desktop stabilisé : T41.1 à T41.6 — **v3.0.0**
- [ ] Web : sessions, rechargement et isolation prouvés ; parité — **v3.1.0-rc.1**
- [ ] Web stabilisé : T41.7 — **v3.1.0**

---

## 12. Risques, dépendances et reports

### 12.1 Risques

| ID | Risque | Probabilité / impact | Réponse |
|---|---|---|---|
| R-01 | Périmètre trop large pour un développeur solo | Élevée / élevé | Jalons publiables ; volet Web après `v3.0.0` |
| R-02 | Dépôt différent des spécifications | Moyenne / élevé | Phase 30 bloquante |
| R-03 | Agent qui réécrit ou dépasse la tâche | Élevée / moyen | Une tâche par session, tests de compatibilité, revue des diffs |
| R-04 | `citeproc-py` insuffisant pour certains styles | Moyenne / moyen | Tests de référence ; limites affichées ; l’interface `CitationProcessor` permet de le remplacer |
| R-05 | Guide institutionnel introuvable ou contradictoire | Élevée / moyen | T36.7 non bloquante ; profil personnalisé |
| R-06 | Fuite de microdonnées vers une IA | Moyenne / très élevé | Liste blanche, valeurs témoins, consentement |
| R-07 | Faille du mode web | Moyenne / très élevé | Auto-hébergement, pas d’inscription libre, T40.3, T41.2. Pas d’exposition sur Internet recommandée sans revue externe |
| R-08 | Limites de Streamlit (sessions, édition de documents) | Moyenne / moyen | Couche services : un autre front-end reste possible ; revue en T33.7 |
| R-09 | 12 Go de RAM partagés en web | Moyenne / moyen | T37, T40.5 |
| R-10 | Changement d’API des fournisseurs IA ou des bibliothèques | Élevée / faible | Adaptateurs isolés, serveurs factices, versions verrouillées |
| R-11 | Internet limité ou coûteux | Élevée / faible | Tests hors ligne, styles embarqués, aucune ressource distante |
| R-13 | Substitution concurrente de fichiers dans les fonctions V1/V2 recevant un `Path` | Faible / élevé | Limite documentée en §7.1 ; dossiers 0700, `verify_tree`, aucun accès système aux utilisateurs ; à réexaminer en T41.7 |
| R-12 | Utilisateur prenant un contrôle documentaire pour une validation scientifique | Moyenne / élevé | Mention explicite, aucun « certifié » |

### 12.2 Dépendances entre phases

```
Desktop : G0 → 30 → 31 → 32 ┬→ 33 → 34 → 35 → 36 ─┐
                            └→ 37 (après T32.6) ──┴→ 38 → T39.1, T40.1, T40.2, T40.4 → T41.1…T41.6
Web     : après v3.0.0 → T39.0 → T39.2…T39.6 → T40.3, T40.5…T40.7 → T41.7
```

En solo, l’ordre est celui de §9.2.

### 12.3 Reporté en V4

Collaboration et partage ; cloud géré, synchronisation, paiement ; SSO/OIDC, rôles fins, annuaires ; Windows et installateur natif ; application mobile ; questionnaires et Kobo/ODK ; laboratoire de simulation ; visualisations avancées (pyramides des âges, etc.) ; API Zotero ; phase 28 de la V2 (selon A-03) ; TMLE, contrôles synthétiques, modèles causaux structurels, facteurs de Bayes généraux, inférence variationnelle, réseaux bayésiens, plans D-optimaux, Taguchi, split-plot ; k-medoids ; traduction des messages du moteur ; marketplace de plugins ; deep learning et calcul distribué.

*Fin du document. Contexte permanent : V1 §2 et §6, V1 §7, V2 §3.2 et §7, V3 §0.2, §2, §3, §7.*
