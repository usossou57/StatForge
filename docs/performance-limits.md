# Limites de performance (T31.1)

Mesures réelles (benchmark `tests/benchmarks/performance/test_performance_benchmarks.py`, marqueur `slow`).

## Machine
- platform: Linux-7.0.0-44-generic-x86_64-with-glibc2.39
- python: 3.11.16
- machine: x86_64
- processor: x86_64
- cpu_count: 8

## Résultats

| Famille | Méthode | Lignes | Temps (s) | RSS avant (MB) | RSS après (MB) | Delta MB | OK |
|---|---|---:|---:|---:|---:|---:|---|
| descriptive | run_summarize_variables | 100000 | 0.2053 | 274.16 | 275.41 | 1.25 | oui |
| diagnostic | run_correlation | 100000 | 0.0452 | 359.62 | 359.62 | 0.0 | oui |
| inference | run_anova | 100000 | 0.3896 | 276.66 | 288.69 | 12.03 | oui |
| inference | run_t_test | 100000 | 0.0095 | 275.41 | 276.66 | 1.25 | oui |
| regression | run_linear_regression | 100000 | 0.2758 | 288.69 | 339.96 | 51.27 | oui |
| regression | run_logistic_regression | 100000 | 0.3297 | 339.96 | 359.62 | 19.65 | oui |
| descriptive | run_summarize_variables | 1000000 | 3.4719 | 404.0 | 406.3 | 2.3 | oui |
| diagnostic | run_correlation | 1000000 | 0.2705 | 1167.09 | 1167.09 | 0.0 | oui |
| inference | run_anova | 1000000 | 3.6284 | 406.3 | 487.93 | 81.63 | oui |
| inference | run_t_test | 1000000 | 0.0488 | 406.3 | 406.3 | 0.0 | oui |
| regression | run_linear_regression | 1000000 | 1.9419 | 487.93 | 959.15 | 471.21 | oui |
| regression | run_logistic_regression | 1000000 | 3.0503 | 959.15 | 1167.09 | 207.95 | oui |

## Limites / notes
- Jeu de données synthétique (graine fixe), colonnes numériques/catégorielles simples.
- Mesure RSS process (`ru_maxrss`, Linux) : indicateur de pic, non une mesure fine par allocation.
- Garde-fou T22 dans le benchmark : échec si RSS > 4096 MB.
- 1M lignes : OK sur les méthodes testées ici ; surveiller régressions sur méthodes plus coûteuses (survie/ML/séries lourdes).
