# Audit V3 — T30.1

Date : 2026-12-26  
Branche : `phase-28-optionnel`  
Portée : audit factuel (aucune correction de code).  

## 1. Sources / preuves

Commandes exécutées (résultats réels observés) :
- `git status --short`
- `ls docs/adr`
- `uv run python --version` → `Python 3.11.16`
- `uv --version` → `uv 0.10.12`
- `uv run python -c "import streamlit; print(streamlit.__version__)"` → `1.54.0`
- `Rscript --version` → `Rscript (R) version 4.6.2 (2026-10-29)` ; `which Rscript` → `/usr/bin/Rscript`
- `uv run ruff check .` → `Found 174 errors.` (`[*] 67 fixable...`, fin de sortie observée)
- `uv run mypy app/` → `Found 8 errors in 3 files (checked 127 source files)`
- `uv run pytest -q` → lancé (commande réelle), exécution longue déplacée en arrière-plan par le harnais (timeout 300s) ; résultat final non observé au moment de la rédaction.
- `uv run python` (introspection registre/signatures/projets) — extraits ci-dessous.

Fichiers inspectés : `docs/adr/*`, `app/agent/llm_provider.py`, `app/agent/tools.py`, `app/agent/catalog.py`, `app/planner/planner.py`, `app/reproducibility/project.py`, `app/statistics/engine_python.py`, `support/Spec-Technique-StatForge-V3.md`, `support/Spec-Technique-Statistical-IDE-v2-pour-Qwen.md`, `projects/statforge_20261226_002031.json`.

## 2. ADR existantes (001-005) vs ADR V3 (006-013)

Constat (commande `ls docs/adr`) : ADR présentes = `ADR-000-template.md`, `ADR-001-python-first.md`, `ADR-002-modular-monolith.md`, `ADR-003-registre-methodes.md`, `ADR-004-dependances-optionnelles.md`, `ADR-005-r-enquetes-meta-sem.md`, `ADR-006-coeur-partage-couche-services.md`, `ADR-007-stockage-et-local-first.md`, `ADR-008-conserver-streamlit.md`, `ADR-009-projet-academique-fichiers-adjoints.md`, `ADR-010-passerelle-confidentialite-ia.md`, `ADR-011-gestionnaire-fournisseurs-ia.md`, `ADR-012-comptes-web.md`, `ADR-013-profils-academiques-et-tracabilite.md`.

- ADR-001 à 005 : présentes (héritage V1/V2).
- ADR-006 à 013 : présentes dans le dépôt. **Écart/proposition** : la spec V3 T30.4 indique qu’elles doivent être tranchées/passées en « Accepté » ou corrigées (arbitrage humain) ; cet audit ne tranche pas.

## 3. Environnement / outils

- Python (venv uv) : `3.11.16` (`uv run python --version`).
- uv : `0.10.12`.
- Streamlit : `1.64.0` (`uv run python -c "import streamlit; print(streamlit.__version__)"`).
- R : `Rscript (R) version 4.6.2` disponible (`/usr/bin/Rscript`).
- OS contexte session : Linux (environnement fourni).

## 4. Arborescence réelle (résumé)

Modules principaux observés (`ls app/`) : `agent/`, `data/`, `diagnostics/`, `multivariate/`, `planner/`, `r_bridge/`, `reports/`, `reproducibility/`, `results/`, `security/`, `statistics/`, `ui/`, `quality/`, `survival/`, `timeseries/`, `longitudinal/`, `survey/`, `meta/`, `causal/`, `ml/`, plus `bayes/`, `errors.py`.
Tests : arborescence `tests/` riche (nombreux dossiers `test_*`), incluant `test_agent/`, `test_planner/`, `benchmarks/`.
Specs/docs support : `support/Spec-Technique-StatForge-V3.md`, `support/Spec-Technique-Statistical-IDE-v2-pour-Qwen.md`, `support/Roadmap-StatForge-V3.md`, `docs/adr/`.

## 5. État des phases (présent / partiel / absent) — constats rapides

| Phase / bloc | Constat | Preuve |
|---|---|---|
| V1 (0-14) | Présent (déclaré réalisé, non vérifié ici) | arborescence `app/`, tests V1, spec V2 §1.1 |
| V2 15-26 | Présent (déclaré réalisé, non vérifié exhaustivement) | modules `app/data`, `app/statistics`, `app/diagnostics`, `app/multivariate`, `app/survival`, `app/timeseries`, `app/longitudinal`, `app/survey`, `app/meta`, `app/causal`, `app/ml`, tests correspondants |
| V2 27.1/27.2/27.4-27.7 | Présents (déclarés réalisés) | `app/agent/catalog.py`, `app/agent/tools.py`, `app/agent/orchestrator.py`, `app/ui/streamlit_app.py` |
| V2 T27.3 | Présent et validé par utilisateur (cette session) | `app/planner/planner.py`, `tests/test_planner/*`, benchmark live 40q (preuve rapportée session, log `/tmp/opencode/t27_3_benchmark_deepseek.log`) |
| V2 T27.8 | Marqué validé par utilisateur dans specs ; tests automatisés présents/complétés | `tests/test_agent/test_tools.py` (paramétré registre), `tests/test_planner/test_tool_catalog.py`, benchmark 40q ; test manuel externe = validation humaine |
| V2 28 (optionnel) | Partiel/présent dans dépôt (non audité fonctionnellement) | `app/bayes/`, `app/quality/` existent ; spec marque ⬜ |
| V2 29 / V3 31 | Non fait | spec V3 table (T31.x ⬜) |
| V3 30-41 | Non démarrés (hors docs/ADR précréés) | spec V3 table ; `app/core`, `app/services`, `app/academic`, `app/references`, `app/users`, `app/deployment` absents |

## 6. Contrats V1/V2 (§7) — comparaison code (échantillon factuel)

> Note : la spec V1 (`Spec-Technique-Statistical-IDE-pour-Qwen.md`) est marquée supprimée dans le worktree (`git status` : `D Spec-Technique-Statistical-IDE-pour-Qwen.md`), donc comparaison V1 faite via code + mentions V2. Comparaison V2 basée sur V2 §7.

| Contrat | Attendu (spec V2 §7 / usage) | Observé (code) | Écart / proposition |
|---|---|---|---|
| `AnalysisResult` | dataclass/contrat stable | `app/results/models.py` présent (non modifié par audit) ; projets JSON contiennent champs résultat/versions/code | Pas d’écart observé par introspection légère ; vérifier complet en T30.2 via `inspect` |
| `LLMProvider.complete(...)` | contrat stable | `GroqProvider.complete(self, messages: list[dict[str, str]], tools: list[dict[str, Any]] | None = None, response_schema: type[BaseModel] | None = None) -> LLMResponse` (inspect) | Signature compatible avec usage observé ; V2 spec mentionne extension non cassante `system`/options — **écart possible à confirmer** sur base class/protocole exact |
| `build_analysis_plan(...)` | signature V1 inchangée | `(question: str, data_dictionary: DataDictionary, llm: LLMProvider) -> AnalysisPlan` (`app/planner/planner.py`) | Conforme |
| `execute_tool(...)` | point d’entrée unique | `(name: str, arguments: dict[str, Any], df: pd.DataFrame | None = None, result: AnalysisResult | None = None, data_dictionary: Any | None = None) -> AnalysisResult | str | list` (`app/agent/tools.py`) | Conforme (signature riche mais stable côté usage) |
| `build_tool_schema(...)` | génération schéma par méthode | `(method_id: str) -> dict[str, Any]` | Conforme |
| Projet / rejeu | sauvegarde/rejeu | `build_project_from_analysis(...) -> AnalysisProject`, `save_analysis(...) -> str`, `replay_analysis(project: AnalysisProject, df: pd.DataFrame) -> AnalysisResult` (`app/reproducibility/project.py`) | Conforme au besoin observé ; T30.2 doit figer champs/signatures |
| `get_method_catalog(...)` | V2 | `(data_dictionary, families=None, available_extras=None) -> list[dict]` (code) | Conforme |

## 7. Registre des méthodes

Commande : `uv run python -c "from app.statistics.registry import list_methods; ..."`
- Nombre de méthodes enregistrées : **80**.
- Familles observées : `descriptive`, `diagnostic`, `inference`, `longitudinal`, `mixed`, `regression`, `survival`, `timeseries`.
- Échantillon IDs : `chi_square`, `t_test`, `anova`, `linear_regression`, `logistic_regression`, `multinomial_logistic_regression`, `firth_logistic`, `compare_models`, `run_correlation`, `run_covariance`.

Écart/proposition : T30.2 devra figer la liste des `method_id` (test de compatibilité) ; audit actuel ne fige pas.

## 8. LLM providers implémentés

Constat code (`app/agent/llm_provider.py`, imports UI/benchmark) :
- `LLMProvider` (base/protocole), `GroqProvider`, `GeminiProvider`, `DeepSeekProvider`.
- UI (`app/ui/streamlit_app.py`) expose sélection Groq/Gemini/DeepSeek.
- Benchmark planner (`tests/test_planner/test_planner_benchmark.py`) supporte Groq/Gemini/DeepSeek.

## 9. Format réel des projets sauvegardés

Exemple inspecté : `projects/statforge_20261226_002031.json`.
Clés observées : `project_id`, `created_at`, `dataset_name`, `dataset_hash`, `dataset_rows`, `dataset_columns`, `research_question`, `proposed_method`, `outcome_variable`, `predictor_variables`, `reference_category`, `study_design`, `confidence`, `rationale`, `assumptions_to_check`, `method`, `sample_size`, `estimates`, `p_values`, `model_metrics`, `diagnostics`, `warnings`, `assumptions_checked`, `generated_code`, `execution_log`, `software_versions`, `preprocessing`, `variables`, `project_path`.
- `software_versions` présent : oui.
- `generated_code` présent : oui.
- `history.jsonl` présent (`projects/history.jsonl`) avec entrées JSONL (dernière ligne inspectée).

Écart/proposition : T30.2 doit archiver une fixture projet V1/V2 de démonstration et tester relecture/rejeu.

## 10. Qualité / résultats réels

### Ruff (`uv run ruff check .`)
- Résultat réel observé : **174 erreurs** (`67 fixables`, `48 hidden fixes` option).
- La sortie observée inclut notamment des erreurs dans `validation/check_registry_phase18.py` (F541, PLR1722) ; l’audit n’a pas corrigé.

### Mypy (`uv run mypy app/`)
- Résultat réel observé : **8 errors in 3 files (checked 127 source files)**.
- Fichiers signalés : `app/agent/llm_provider.py` (2), `app/survey/calibration.py` (1), `app/ui/streamlit_app.py` (5).
- Contexte : `app/agent/llm_provider.py` et `app/ui/streamlit_app.py` sont modifiés dans le worktree (non committés au moment de l’audit) ; les erreurs peuvent refléter l’état local courant.

### Pytest (`uv run pytest -q`)
- Commande lancée réellement.
- Résultat réel (fin d'exécution capturée) : **2 failed, 1372 passed, 3 skipped, 171 warnings in 621.16s (0:10:21)**.
- Échecs observés :
  - `FAILED tests/test_planner/test_planner.py::test_research_questions_fixture_covers_all_families`
  - `FAILED tests/test_timeseries/test_integration.py::test_registry_lists_timeseries_methods`
- Proposition : analyser ces 2 échecs (lien éventuel avec modifications locales du planner/fixture ou état registre/séries temporelles) avant conclusion de stabilisation ; ne pas corriger hors périmètre T30.1.

## 11. Sécurité / confidentialité (constat initial T30.1, audit détaillé T30.3)

Constat initial limité (non exhaustif) :
- `LLMProvider.complete` reçoit `messages/tools/response_schema` (pas de DataFrame dans signature).
- `execute_tool` accepte `df` localement (exécution) mais ce n’est pas la même chose que l’envoi LLM ; le flux réel d’envoi doit être audité en T30.3.
- `replay_analysis` prend `(project, df)` et exécute via chemin de rejeu (à vérifier en détail T30.3).
- T30.3 requis pour classer C-02/C-03/C-06/C-12/C-13 avec preuves.

## 12. Écarts / risques (propositions, sans correction)

1. **Pytest résultat non capturé** (blocage de preuve) — relancer et archiver la sortie complète.
2. **Ruff 174 erreurs / Mypy 8 erreurs** — créer backlog de stabilisation (phase 31/41) ; ne pas corriger hors périmètre.
3. **Spec V1 supprimée du worktree** (`D Spec-Technique-Statistical-IDE-pour-Qwen.md`) — confirmer intention (git) ; risque de perte de référence locale.
4. **ADR-006..013 présentes mais statut à trancher** — T30.4 humain.
5. **Contrats V1/V2 non figés par tests de compat** — faire T30.2.
6. **C-11 (T27.5-T27.7 V2 mal formées)** — corrigé dans cette tâche (voir section 13).

## 13. Action documentaire réalisée (T30.1)

- Correction C-11 appliquée dans `support/Spec-Technique-Statistical-IDE-v2-pour-Qwen.md` : lignes T27.5–T27.7 reformatées avec colonnes `Fichier principal` et `Statut` séparées (`| app/ui/ | ✅ |`).


## 14. T30.3 — Audit sécurité et confidentialité (baseline)

Preuves : `tests/compat/test_privacy_baseline.py` (xfail C-02/T32.5), inspection code.

### Classification C-02 / C-03 / C-06 / C-12 / C-13

| ID | Statut | Preuve | Détail / proposition |
|---|---|---|---|
| C-02 | **Confirmé** | `tests/compat/test_privacy_baseline.py::test_planner_does_not_send_witness_metadata_values` (XFAIL, ref T32.5) ; `app/planner/planner.py` `_variables_summary()` inclut `semantic_type` et `levels[:5]` | Le planner envoie des métadonnées dictionnaire au LLM ; les valeurs témoins de `levels` apparaissent dans les messages. `source_path`/labels non observés dans ce prompt, mais la surface de fuite existe (DataDictionary contient labels/source_path). Proposition : T32.5 passerelle liste blanche. |
| C-03 | **Confirmé** | `app/security/sandbox.py` `ALLOWED_IMPORTS` = pandas,numpy,scipy,statsmodels,matplotlib,math (+ sous-modules) | La sandbox n’autorise pas scikit-learn/lifelines/etc. Le code généré V2 peut importer d’autres libs (risque d’exécution sandbox refusée). Proposition : ne pas élargir automatiquement ; décision explicite + tests si extension. |
| C-06 | **Confirmé** | `app/statistics/regression.py` (`compare_models(...) -> dict`) ; `app/statistics/registry.py` enregistre `compare_models` dans `_v1_callables` | Contrat registre annonce fonction retournant `AnalysisResult` (spec) mais `compare_models` retourne `dict` et est enregistré. Proposition : T30.2+ADR/implémentation réelle à trancher, pas de changement silencieux. |
| C-12 | **Partiellement infirmé / risque résiduel** | `app/reproducibility/project.py::replay_analysis()` construit des arguments puis appelle `execute_tool(name, arguments, df)` ; n’exécute pas `generated_code` archivé | Le rejeu actuel ne fait pas `exec` du code archivé : il rejoue via registre/outils. Le constat “exécute du code archivé” est **infirmé pour l’implémentation actuelle** ; mais un projet importé reste une entrée non fiable et le code archivé est stocké (risque de confiance). Proposition : conserver blocage projets importés (T34.5/T40.4) et traiter le risque selon spec V3. |
| C-13 | **Confirmé** | `app/data/importers.py::import_sql()` accepte `connection_url` libre + requête SQL, contrôle SELECT seulement | URL libre (ex: `sqlite:///...`) peut lire des fichiers accessibles au process. Aucun garde-fou mode web. Proposition : désactiver `import_sql` en mode web (T40.3). |

### Inventaire appels `complete` / outils / HTTP

- `LLMProvider.complete` défini dans `app/agent/llm_provider.py` (5 définitions : base + 4 providers). Providers observés : Groq, Gemini, DeepSeek (et base/protocole).
- Couche HTTP : `httpx.Client` direct vers APIs (`https://api.groq.com/openai/v1`, Google Gemini endpoint, DeepSeek endpoint) ; pas de SDK officiel observé.
- Outils : `execute_tool` (`app/agent/tools.py`) point d’entrée unique ; le LLM reçoit des schémas d’outils (`build_tool_schema`) mais l’exécution se fait localement.
- Replay : `replay_analysis` (`app/reproducibility/project.py`) → normalise méthode → construit arguments → `execute_tool(...)`. Pas d’appel `exec` du code archivé.

### Limites de cet audit

- Pas de capture réseau réelle hors tests factices.
- Audit complet de tous les chemins agent/orchestrator/UI non exhaustif (T30.3 baseline minimale livrée).
- Pytest global a 2 échecs (voir §10).
