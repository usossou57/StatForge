"""Wrappers exposant les fonctions statistiques au tool calling du LLM.

Ce module est le SEUL point d'entrée par lequel l'AI Layer déclenche un calcul
statistique. Il ne reçoit jamais de DataFrame brut depuis le LLM — uniquement
des noms de variables et des arguments structurés.

Contraintes respectées :
    T8  : aucun DataFrame brut envoyé au LLM
    T9  : passage par execute_tool, jamais d'appel direct aux fonctions stats
    T14 : confirmation humaine pour les actions modifiant l'état (gérée par l'orchestrator)
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from app.results.models import AnalysisResult

# Propriétés communes de description du plan de sondage (Phase 23)
_SURVEY_DESIGN_PROPERTIES: dict[str, Any] = {
    "weight": {
        "type": ["string", "null"],
        "description": "Colonne des poids de sondage (optionnel)",
    },
    "strata": {
        "type": ["string", "null"],
        "description": "Colonne des strates (optionnel)",
    },
    "cluster": {
        "type": ["string", "null"],
        "description": "Colonne de l'unité primaire d'échantillonnage (UPE, optionnel)",
    },
    "fpc": {
        "type": ["string", "null"],
        "description": "Colonne de correction de population finie (optionnel)",
    },
    "nest": {
        "type": "boolean",
        "default": False,
        "description": "Indique si les grappes sont imbriquées dans les strates",
    },
    "domain": {
        "type": ["string", "null"],
        "description": "Colonne définissant les sous-populations (domaines, optionnel)",
    },
}

# ──────────────────────────────────────────────────────────────────────
# Schémas JSON des outils exposés au LLM (tool calling OpenAI-compatible)
# ──────────────────────────────────────────────────────────────────────
TOOL_SCHEMAS: list[dict[str, Any]] = [
    # ── Tests classiques (Phase 3) ───────────────────────────────────
    {
        "type": "function",
        "function": {
            "name": "run_chi_square",
            "description": (
                "Test du chi-carré d'indépendance entre deux variables catégorielles. "
                "Utilise scipy.stats.chi2_contingency."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "var1": {
                        "type": "string",
                        "description": "Nom de la première variable catégorielle",
                    },
                    "var2": {
                        "type": "string",
                        "description": "Nom de la deuxième variable catégorielle",
                    },
                },
                "required": ["var1", "var2"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_t_test",
            "description": (
                "Test t de Student pour comparer les moyennes d'une variable numérique "
                "entre 2 groupes. Le groupe doit avoir exactement 2 modalités."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "outcome": {
                        "type": "string",
                        "description": "Nom de la variable numérique (outcome)",
                    },
                    "group": {
                        "type": "string",
                        "description": "Nom de la variable catégorielle à 2 modalités (groupes)",
                    },
                },
                "required": ["outcome", "group"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_anova",
            "description": (
                "Analyse de variance (ANOVA) pour comparer les moyennes d'une variable "
                "numérique entre 3 groupes ou plus."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "outcome": {
                        "type": "string",
                        "description": "Nom de la variable numérique (outcome)",
                    },
                    "group": {
                        "type": "string",
                        "description": "Nom de la variable catégorielle (groupes)",
                    },
                },
                "required": ["outcome", "group"],
            },
        },
    },
    # ── Régressions (Phases 3 et 6) ──────────────────────────────────
    {
        "type": "function",
        "function": {
            "name": "run_linear_regression",
            "description": (
                "Régression linéaire multiple (OLS) via statsmodels.formula.api.ols. "
                "Outcome numérique continu, prédicteurs numériques ou catégoriels."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "outcome": {
                        "type": "string",
                        "description": "Nom de la variable numérique (outcome)",
                    },
                    "predictors": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Liste des noms des variables prédictives",
                    },
                },
                "required": ["outcome", "predictors"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_logistic_regression",
            "description": (
                "Régression logistique binaire via statsmodels.api.Logit. "
                "Outcome binaire (0/1), prédicteurs numériques ou catégoriels."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "outcome": {
                        "type": "string",
                        "description": "Nom de la variable binaire (outcome, 0/1)",
                    },
                    "predictors": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Liste des noms des variables prédictives",
                    },
                    "reference_category": {
                        "type": "string",
                        "description": (
                            "Catégorie de référence pour les prédicteurs catégoriels (optionnel)"
                        ),
                    },
                },
                "required": ["outcome", "predictors"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_multinomial_logistic_regression",
            "description": (
                "Régression logistique multinomiale via statsmodels.api.MNLogit. "
                "Outcome catégoriel à 3 modalités ou plus."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "outcome": {
                        "type": "string",
                        "description": "Nom de la variable catégorielle (outcome, >= 3 modalités)",
                    },
                    "predictors": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Liste des noms des variables prédictives",
                    },
                },
                "required": ["outcome", "predictors"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_firth_logistic",
            "description": (
                "Régression logistique de Firth (correction de biais pour séparation "
                "complète/quasi-séparation). Tente firthlogist (Python), repli sur R."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "outcome": {
                        "type": "string",
                        "description": "Nom de la variable binaire (outcome, 0/1)",
                    },
                    "predictors": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Liste des noms des variables prédictives",
                    },
                },
                "required": ["outcome", "predictors"],
            },
        },
    },
    # ── Diagnostics (Phase 5) ────────────────────────────────────────
    {
        "type": "function",
        "function": {
            "name": "check_multicollinearity",
            "description": (
                "Vérifie la multicolinéarité entre prédicteurs via le VIF. "
                "Seuils : VIF > 10 → CERTAIN_ISSUE, VIF > 5 → PROBABLE_ISSUE."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "predictors": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Liste des noms des variables prédictives",
                    },
                },
                "required": ["predictors"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_sample_size",
            "description": (
                "Vérifie la taille d'échantillon selon la règle EPV (Events Per Variable). "
                "Au moins 10 événements par variable prédicteur pour la régression logistique."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "method": {
                        "type": "string",
                        "description": (
                            "Méthode statistique ('logistic_regression', 'linear_regression', etc.)"
                        ),
                    },
                    "n_predictors": {
                        "type": "integer",
                        "description": "Nombre de variables prédictives",
                    },
                },
                "required": ["method", "n_predictors"],
            },
        },
    },
    # ── Survie et fiabilité (Phase 21) ───────────────────────────────
    {
        "type": "function",
        "function": {
            "name": "run_kaplan_meier",
            "description": (
                "Estimation de Kaplan-Meier de la fonction de survie, avec médiane "
                "et intervalle de confiance. Groupe optionnel pour des courbes stratifiées."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "duration": {"type": "string", "description": "Variable de durée"},
                    "event": {
                        "type": "string",
                        "description": "Indicatrice d'événement (1 = événement, 0 = censuré)",
                    },
                    "group": {
                        "type": "string",
                        "description": "Variable de regroupement optionnelle",
                    },
                    "confidence_level": {
                        "type": "number",
                        "description": "Niveau de confiance (défaut 0.95)",
                    },
                },
                "required": ["duration", "event"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_logrank_test",
            "description": "Test de log-rank comparant la survie entre exactement deux groupes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "duration": {"type": "string", "description": "Variable de durée"},
                    "event": {
                        "type": "string",
                        "description": "Indicatrice d'événement (1 = événement, 0 = censuré)",
                    },
                    "group": {"type": "string", "description": "Variable de groupe (2 modalités)"},
                },
                "required": ["duration", "event", "group"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_cox_ph",
            "description": (
                "Modèle de Cox à risques proportionnels : hazard ratios, IC et "
                "diagnostic des risques proportionnels."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "duration": {"type": "string", "description": "Variable de durée"},
                    "event": {
                        "type": "string",
                        "description": "Indicatrice d'événement (1 = événement, 0 = censuré)",
                    },
                    "predictors": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Variables explicatives",
                    },
                    "strata": {"type": "string", "description": "Variable de stratification optionnelle"},
                    "entry": {"type": "string", "description": "Variable de troncature à gauche optionnelle"},
                    "penalizer": {"type": "number", "description": "Pénalisation ridge (défaut 0)"},
                },
                "required": ["duration", "event", "predictors"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_aft",
            "description": (
                "Modèle AFT paramétrique (Weibull, log-normal ou log-logistique) "
                "avec facteurs d'accélération et AIC."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "duration": {"type": "string", "description": "Variable de durée"},
                    "event": {
                        "type": "string",
                        "description": "Indicatrice d'événement (1 = événement, 0 = censuré)",
                    },
                    "predictors": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Variables explicatives",
                    },
                    "distribution": {
                        "type": "string",
                        "enum": ["weibull", "lognormal", "loglogistic"],
                        "description": "Distribution paramétrique (défaut weibull)",
                    },
                    "penalizer": {"type": "number", "description": "Pénalisation ridge (défaut 0)"},
                },
                "required": ["duration", "event", "predictors"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_cumulative_incidence",
            "description": (
                "Risques concurrents : incidence cumulative par Aalen-Johansen "
                "pour un type d'événement d'intérêt."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "duration": {"type": "string", "description": "Variable de durée"},
                    "event_type": {
                        "type": "string",
                        "description": "Variable de type d'événement (0 = censuré)",
                    },
                    "event_of_interest": {
                        "type": ["integer", "string"],
                        "description": "Code du type d'événement d'intérêt",
                    },
                    "group": {"type": "string", "description": "Variable de regroupement optionnelle"},
                },
                "required": ["duration", "event_type", "event_of_interest"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_weibull_reliability",
            "description": (
                "Analyse de fiabilité Weibull : paramètres de forme/échelle, "
                "MTTF, vie B10 et courbe de fiabilité."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "duration": {"type": "string", "description": "Variable de durée"},
                    "event": {
                        "type": "string",
                        "description": "Indicatrice d'événement (1 = événement, 0 = censuré)",
                    },
                    "confidence_level": {
                        "type": "number",
                        "description": "Niveau de confiance (défaut 0.95)",
                    },
                },
                "required": ["duration", "event"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_cox_frailty",
            "description": (
                "Modèle de Cox avec effets aléatoires de type frailty via R "
                "(survival::coxph + frailty)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "duration": {"type": "string", "description": "Variable de durée"},
                    "event": {
                        "type": "string",
                        "description": "Indicatrice d'événement (1 = événement, 0 = censuré)",
                    },
                    "predictors": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Variables explicatives",
                    },
                    "cluster": {"type": "string", "description": "Variable de regroupement (frailty)"},
                    "entry": {"type": "string", "description": "Variable de troncature à gauche optionnelle"},
                },
                "required": ["duration", "event", "predictors", "cluster"],
            },
        },
    },
    # ── Séries temporelles (Phase 22) ────────────────────────────────
    {
        "type": "function",
        "function": {
            "name": "run_stl_decomposition",
            "description": (
                "Décomposition STL d'une série temporelle (tendance, saisonnalité, "
                "résidu) via statsmodels.tsa.seasonal.STL. La colonne temporelle doit "
                "être datetime avec une fréquence régulière (D, W, M, Q, Y)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "time": {
                        "type": "string",
                        "description": "Nom de la colonne temporelle datetime",
                    },
                    "value": {
                        "type": "string",
                        "description": "Nom de la colonne numérique des valeurs",
                    },
                    "period": {
                        "type": "integer",
                        "description": "Période de saisonnalité (entier >= 2, défaut 12)",
                    },
                },
                "required": ["time", "value", "period"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_holt_winters",
            "description": (
                "Lissage exponentiel de Holt-Winters via "
                "statsmodels.tsa.holtwinters.ExponentialSmoothing. La colonne "
                "temporelle doit être datetime avec une fréquence régulière "
                "(D, W, M, Q, Y)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "time": {
                        "type": "string",
                        "description": "Nom de la colonne temporelle datetime",
                    },
                    "value": {
                        "type": "string",
                        "description": "Nom de la colonne numérique des valeurs",
                    },
                    "seasonal_periods": {
                        "type": ["integer", "null"],
                        "description": "Période saisonnière (entier >= 2 si seasonal actif)",
                    },
                    "trend": {
                        "type": ["string", "null"],
                        "enum": ["add", "mul", None],
                        "description": "Composante de tendance : None, 'add' ou 'mul'",
                    },
                    "seasonal": {
                        "type": ["string", "null"],
                        "enum": ["add", "mul", None],
                        "description": "Composante saisonnière : None, 'add' ou 'mul'",
                    },
                },
                "required": ["time", "value", "seasonal_periods", "trend", "seasonal"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_adf_test",
            "description": (
                "Test de racine unitaire d'Augmented Dickey-Fuller via "
                "statsmodels.tsa.stattools.adfuller. H0 : racine unitaire "
                "(non-stationnarité). Produit NON_STATIONARY_SERIES si H0 "
                "n'est pas rejetée. La colonne temporelle doit être datetime "
                "avec une fréquence régulière (D, W, M, Q, Y)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "time": {
                        "type": "string",
                        "description": "Nom de la colonne temporelle datetime",
                    },
                    "value": {
                        "type": "string",
                        "description": "Nom de la colonne numérique des valeurs",
                    },
                    "regression": {
                        "type": "string",
                        "enum": ["c", "ct", "ctt", "n"],
                        "description": (
                            "Spécification déterministe : 'c' (constante), "
                            "'ct' (constante + tendance), 'ctt' ou 'n'"
                        ),
                    },
                    "maxlag": {
                        "type": ["integer", "null"],
                        "description": "Décalages maximaux (None = défaut)",
                    },
                    "autolag": {
                        "type": ["string", "null"],
                        "enum": ["AIC", "BIC", "t-stat", None],
                        "description": "Critère de sélection des décalages",
                    },
                },
                "required": ["time", "value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_kpss_test",
            "description": (
                "Test de stationnarité KPSS via "
                "statsmodels.tsa.stattools.kpss. H0 : stationnarité. Produit "
                "NON_STATIONARY_SERIES si H0 est rejetée. La colonne "
                "temporelle doit être datetime avec une fréquence régulière "
                "(D, W, M, Q, Y)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "time": {
                        "type": "string",
                        "description": "Nom de la colonne temporelle datetime",
                    },
                    "value": {
                        "type": "string",
                        "description": "Nom de la colonne numérique des valeurs",
                    },
                    "regression": {
                        "type": "string",
                        "enum": ["c", "ct"],
                        "description": (
                            "'c' (stationnarité au niveau) ou 'ct' "
                            "(stationnarité autour d'une tendance)"
                        ),
                    },
                    "nlags": {
                        "type": ["string", "integer"],
                        "description": (
                            "Décalages de Newey-West : 'auto', 'legacy' ou "
                            "entier >= 1"
                        ),
                    },
                },
                "required": ["time", "value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_cointegration_test",
            "description": (
                "Test de cointégration d'Engle-Granger (bivarié) ou de "
                "Johansen (multivarié) via statsmodels. Production de "
                "NON_STATIONARY_SERIES en l'absence de cointégration. Les "
                "séries partagent une colonne temporelle datetime régulière "
                "(D, W, M, Q, Y)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "time": {
                        "type": "string",
                        "description": "Nom de la colonne temporelle datetime",
                    },
                    "variables": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Noms des variables numériques à tester",
                    },
                    "method": {
                        "type": "string",
                        "enum": ["auto", "engle_granger", "johansen"],
                        "description": "Méthode de cointégration",
                    },
                    "trend": {
                        "type": "string",
                        "enum": ["n", "c", "ct", "ctt"],
                        "description": "Spécification déterministe",
                    },
                    "maxlag": {
                        "type": ["integer", "null"],
                        "description": "Décalages maximaux (Engle-Granger)",
                    },
                    "autolag": {
                        "type": ["string", "null"],
                        "enum": ["aic", "bic", "t-stat", None],
                        "description": "Critère de sélection (Engle-Granger)",
                    },
                    "k_ar_diff": {
                        "type": "integer",
                        "description": "Décalages en différences (Johansen, >= 0)",
                    },
                },
                "required": ["time", "variables"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_granger_causality",
            "description": (
                "Test de causalité de Granger de cause vers effect via "
                "statsmodels.tsa.stattools.grangercausalitytests. Rappelle "
                "que la causalité de Granger est prédictive et ne démontre "
                "pas une causalité au sens causal."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "time": {
                        "type": "string",
                        "description": "Nom de la colonne temporelle datetime",
                    },
                    "cause": {
                        "type": "string",
                        "description": "Variable candidate cause",
                    },
                    "effect": {
                        "type": "string",
                        "description": "Variable candidate effet",
                    },
                    "max_lag": {
                        "type": "integer",
                        "description": "Décalage maximal testé (entier >= 1)",
                    },
                },
                "required": ["time", "cause", "effect", "max_lag"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_arima",
            "description": (
                "Modèle ARIMA / SARIMA / SARIMAX via "
                "statsmodels.tsa.arima.model.ARIMA. Si 'order' est omis, "
                "recherche par AIC sur une grille bornée (p, q <= 3, d <= 2) "
                "consignée dans execution_log. Diagnostics : convergence et "
                "Ljung-Box des résidus (AUTOCORRELATED_RESIDUALS). La "
                "colonne temporelle doit être datetime avec une fréquence "
                "régulière (D, W, M, Q, Y)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "time": {
                        "type": "string",
                        "description": "Nom de la colonne temporelle datetime",
                    },
                    "value": {
                        "type": "string",
                        "description": "Nom de la colonne numérique des valeurs",
                    },
                    "order": {
                        "type": ["array", "null"],
                        "items": {"type": "integer", "minimum": 0},
                        "minItems": 3,
                        "maxItems": 3,
                        "description": (
                            "Ordre (p, d, q) ; null = recherche AIC bornée"
                        ),
                    },
                    "seasonal_order": {
                        "type": ["array", "null"],
                        "items": {"type": "integer", "minimum": 0},
                        "minItems": 4,
                        "maxItems": 4,
                        "description": "Ordre saisonnier (P, D, Q, s) ou null",
                    },
                    "exog": {
                        "type": ["array", "null"],
                        "items": {"type": "string"},
                        "description": (
                            "Noms des colonnes exogènes (SARIMAX) ou null"
                        ),
                    },
                },
                "required": ["time", "value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_var",
            "description": (
                "Modèle vectoriel autorégressif (VAR) via "
                "statsmodels.tsa.vector_ar.var_model.VAR. Fournit les "
                "coefficients par équation, les IRF non orthogonalisées et "
                "orthogonalisées (Cholesky) dans model_metrics['tables'], le "
                "test de Ljung-Box par équation (AUTOCORRELATED_RESIDUALS) "
                "et le diagnostic de stabilité (NON_STATIONARY_SERIES). La "
                "colonne temporelle doit être datetime avec une fréquence "
                "régulière (D, W, M, Q, Y)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "time": {
                        "type": "string",
                        "description": "Nom de la colonne temporelle datetime",
                    },
                    "variables": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 2,
                        "description": (
                            "Noms des variables endogènes numériques "
                            "(au moins deux)"
                        ),
                    },
                    "max_lag": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Décalage maximal commun (entier >= 1)",
                    },
                },
                "required": ["time", "variables", "max_lag"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_vecm",
            "description": (
                "Modèle vectoriel à correction d'erreur (VECM) via "
                "statsmodels.tsa.vector_ar.vecm.VECM. Fournit alpha, beta "
                "normalisé, gamma et les termes déterministes, les IRF dans "
                "model_metrics['tables'], le test de Ljung-Box par équation "
                "(AUTOCORRELATED_RESIDUALS) et le diagnostic de stabilité "
                "(NON_STATIONARY_SERIES). Le rang de cointégration fourni "
                "n'est pas testé par cet outil. La colonne temporelle doit "
                "être datetime avec une fréquence régulière (D, W, M, Q, Y)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "time": {
                        "type": "string",
                        "description": "Nom de la colonne temporelle datetime",
                    },
                    "variables": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 2,
                        "description": (
                            "Noms des variables endogènes numériques "
                            "(au moins deux)"
                        ),
                    },
                    "coint_rank": {
                        "type": "integer",
                        "minimum": 1,
                        "description": (
                            "Rang de cointégration (1 <= r < nombre de "
                            "variables)"
                        ),
                    },
                    "k_ar_diff": {
                        "type": "integer",
                        "minimum": 0,
                        "description": (
                            "Nombre de décalages en différences (entier >= 0)"
                        ),
                    },
                },
                "required": ["time", "variables", "coint_rank", "k_ar_diff"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_garch",
            "description": (
                "Modèle GARCH(p, q) de volatilité conditionnelle via "
                "arch.univariate.arch_model. Fournit les paramètres estimés, "
                "les critères d'information, le test de Ljung-Box sur les "
                "résidus standardisés (AUTOCORRELATED_RESIDUALS) et le "
                "diagnostic de convergence (NONCONVERGENCE). La colonne "
                "temporelle doit être datetime avec une fréquence régulière "
                "(D, W, M, Q, Y)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "time": {
                        "type": "string",
                        "description": "Nom de la colonne temporelle datetime",
                    },
                    "value": {
                        "type": "string",
                        "description": "Nom de la colonne numérique des valeurs",
                    },
                    "p": {
                        "type": "integer",
                        "minimum": 1,
                        "default": 1,
                        "description": "Ordre ARCH (entier >= 1)",
                    },
                    "q": {
                        "type": "integer",
                        "minimum": 0,
                        "default": 1,
                        "description": "Ordre GARCH (entier >= 0)",
                    },
                    "mean": {
                        "type": "string",
                        "default": "Constant",
                        "description": (
                            "Modèle de moyenne (Constant, Zero, AR, ...)"
                        ),
                    },
                    "dist": {
                        "type": "string",
                        "default": "normal",
                        "description": (
                            "Distribution des innovations "
                            "(normal, t, skewstudent, ged)"
                        ),
                    },
                },
                "required": ["time", "value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_local_level_model",
            "description": (
                "Modèle de niveau local (espace d'état, filtre de Kalman) via "
                "statsmodels.tsa.statespace.structural.UnobservedComponents. "
                "Le niveau latent suit une marche aléatoire. Retourne les "
                "variances estimées, la log-vraisemblance, les valeurs ajustées "
                "et le diagnostic Ljung-Box (AUTOCORRELATED_RESIDUALS). La colonne "
                "temporelle doit être datetime avec fréquence régulière (D, W, M, Q, Y)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "time": {
                        "type": "string",
                        "description": "Nom de la colonne temporelle datetime",
                    },
                    "value": {
                        "type": "string",
                        "description": "Nom de la colonne numérique des valeurs",
                    },
                },
                "required": ["time", "value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_unobserved_components",
            "description": (
                "Modèle de composantes non observées (espace d'état, filtre de "
                "Kalman) via statsmodels.tsa.statespace.structural.UnobservedComponents. "
                "Permet de spécifier niveau, tendance et période saisonnière. "
                "Retourne les paramètres estimés, la log-vraisemblance, les "
                "valeurs ajustées et le diagnostic Ljung-Box (AUTOCORRELATED_RESIDUALS). "
                "La colonne temporelle doit être datetime avec fréquence régulière (D, W, M, Q, Y)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "time": {
                        "type": "string",
                        "description": "Nom de la colonne temporelle datetime",
                    },
                    "value": {
                        "type": "string",
                        "description": "Nom de la colonne numérique des valeurs",
                    },
                    "level": {
                        "type": ["string", "boolean"],
                        "default": "local level",
                        "description": (
                            "Type de niveau (ex: 'local level', 'local linear trend', "
                            "'random walk', true/false)"
                        ),
                    },
                    "trend": {
                        "type": "boolean",
                        "default": False,
                        "description": "Inclure une composante de tendance",
                    },
                    "seasonal": {
                        "type": ["integer", "null"],
                        "default": None,
                        "description": "Période saisonnière (entier >= 2) ou null",
                    },
                },
                "required": ["time", "value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_forecast_series",
            "description": (
                "Prévision de série temporelle hors échantillon. Le modèle est "
                "réajusté sur l'historique complet puis projette 'horizon' pas. "
                "Modèles supportés : arima, holt_winters, local_level_model. "
                "Aucune donnée future n'est utilisée pour l'ajustement."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "time": {"type": "string", "description": "Colonne temporelle datetime"},
                    "value": {"type": "string", "description": "Colonne numérique"},
                    "model": {"type": "string", "description": "Modèle (arima, holt_winters, local_level_model)"},
                    "horizon": {"type": "integer", "minimum": 1, "default": 12},
                    "model_params": {"type": "object", "description": "Paramètres du modèle (ex: order pour ARIMA)"}
                },
                "required": ["time", "value"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run_backtest",
            "description": (
                "Backtesting par origine glissante (rolling origin), sans "
                "validation croisée aléatoire. Métriques : MAE, RMSE, MAPE "
                "(None si zéros), MASE. Modèles : arima, holt_winters, local_level_model."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "time": {"type": "string", "description": "Colonne temporelle datetime"},
                    "value": {"type": "string", "description": "Colonne numérique"},
                    "model": {"type": "string", "description": "Modèle"},
                    "initial_window": {"type": "integer", "minimum": 1, "description": "Taille fenêtre initiale"},
                    "horizon": {"type": "integer", "minimum": 1, "description": "Horizon de prévision"},
                    "step": {"type": "integer", "minimum": 1, "description": "Pas de glissement"},
                    "model_params": {"type": "object", "description": "Paramètres du modèle"}
                },
                "required": ["time", "value", "model", "initial_window", "horizon", "step"]
            }
        }
    },
    # ── Panel / Économétrie (Phase 22 T22.8) ────────────────────────
    {
        "type": "function",
        "function": {
            "name": "run_panel_fixed_effects",
            "description": "Modèle panel à effets fixes (within) via linearmodels. Erreurs robustes/clusterisées par entité en option.",
            "parameters": {
                "type": "object",
                "properties": {
                    "entity": {"type": "string", "description": "Colonne identifiant l'entité"},
                    "time": {"type": "string", "description": "Colonne temporelle/période"},
                    "outcome": {"type": "string", "description": "Variable dépendante numérique"},
                    "predictors": {"type": "array", "items": {"type": "string"}, "minItems": 1, "description": "Prédicteurs numériques"},
                    "cov_type": {"type": "string", "default": "unadjusted", "description": "unadjusted, robust ou clustered"},
                    "cluster_entity": {"type": "boolean", "default": False, "description": "Clusteriser les erreurs par entité"}
                },
                "required": ["entity", "time", "outcome", "predictors"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run_panel_random_effects",
            "description": "Modèle panel à effets aléatoires via linearmodels.",
            "parameters": {
                "type": "object",
                "properties": {
                    "entity": {"type": "string"},
                    "time": {"type": "string"},
                    "outcome": {"type": "string"},
                    "predictors": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                    "cov_type": {"type": "string", "default": "unadjusted"},
                    "cluster_entity": {"type": "boolean", "default": False}
                },
                "required": ["entity", "time", "outcome", "predictors"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run_first_difference",
            "description": "Modèle panel en premières différences via linearmodels.",
            "parameters": {
                "type": "object",
                "properties": {
                    "entity": {"type": "string"},
                    "time": {"type": "string"},
                    "outcome": {"type": "string"},
                    "predictors": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                    "cov_type": {"type": "string", "default": "unadjusted"},
                    "cluster_entity": {"type": "boolean", "default": False}
                },
                "required": ["entity", "time", "outcome", "predictors"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run_hausman_test",
            "description": "Test de Hausman FE vs RE (statistique calculée à partir des estimations FE/RE ; exception documentée, linearmodels ne fournit pas ce test).",
            "parameters": {
                "type": "object",
                "properties": {
                    "entity": {"type": "string"},
                    "time": {"type": "string"},
                    "outcome": {"type": "string"},
                    "predictors": {"type": "array", "items": {"type": "string"}, "minItems": 1}
                },
                "required": ["entity", "time", "outcome", "predictors"]
            }
        }
    },
    # ── Variables instrumentales (Phase 22 T22.9) ────────────────────
    {
        "type": "function",
        "function": {
            "name": "run_iv_2sls",
            "description": "Régression IV 2SLS via linearmodels. Rapporte première étape (F), Sargan, Wu-Hausman ; alerte WEAK_INSTRUMENT si F < 10.",
            "parameters": {
                "type": "object",
                "properties": {
                    "outcome": {"type": "string"},
                    "endogenous": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                    "instruments": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                    "exogenous": {"type": "array", "items": {"type": "string"}},
                    "cov_type": {"type": "string", "default": "robust"},
                    "add_constant": {"type": "boolean", "default": True}
                },
                "required": ["outcome", "endogenous", "instruments"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run_iv_liml",
            "description": "Régression IV LIML via linearmodels. Rapporte première étape, Sargan, Wu-Hausman.",
            "parameters": {
                "type": "object",
                "properties": {
                    "outcome": {"type": "string"},
                    "endogenous": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                    "instruments": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                    "exogenous": {"type": "array", "items": {"type": "string"}},
                    "cov_type": {"type": "string", "default": "robust"},
                    "add_constant": {"type": "boolean", "default": True}
                },
                "required": ["outcome", "endogenous", "instruments"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run_iv_gmm",
            "description": "Régression IV GMM via linearmodels. Rapporte première étape, Hansen J (j_stat).",
            "parameters": {
                "type": "object",
                "properties": {
                    "outcome": {"type": "string"},
                    "endogenous": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                    "instruments": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                    "exogenous": {"type": "array", "items": {"type": "string"}},
                    "cov_type": {"type": "string", "default": "robust"},
                    "add_constant": {"type": "boolean", "default": True}
                },
                "required": ["outcome", "endogenous", "instruments"]
            }
        }
    },
    # ── Modèles R (Phase 22 T22.10) ──────────────────────────────────
    {
        "type": "function",
        "function": {
            "name": "run_tobit",
            "description": "Modèle Tobit (censuré) via R (AER::tobit). engine=r.",
            "parameters": {
                "type": "object",
                "properties": {
                    "outcome": {"type": "string"},
                    "predictors": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                    "left": {"type": "number", "default": 0.0},
                    "right": {"type": ["number", "null"], "default": None}
                },
                "required": ["outcome", "predictors"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run_heckman",
            "description": "Modèle de sélection de Heckman via R (sampleSelection::heckit). engine=r.",
            "parameters": {
                "type": "object",
                "properties": {
                    "selection_outcome": {"type": "string"},
                    "selection_predictors": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                    "outcome": {"type": "string"},
                    "outcome_predictors": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                    "method": {"type": "string", "default": "2step"}
                },
                "required": ["selection_outcome", "selection_predictors", "outcome", "outcome_predictors"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run_dynamic_panel_gmm",
            "description": "Panel dynamique GMM (Arellano-Bond) via R (plm::pgmm). engine=r.",
            "parameters": {
                "type": "object",
                "properties": {
                    "entity": {"type": "string"},
                    "time": {"type": "string"},
                    "outcome": {"type": "string"},
                    "predictors": {"type": "array", "items": {"type": "string"}},
                    "lags": {"type": "integer", "default": 1},
                    "transformation": {"type": "string", "default": "d"},
                    "model": {"type": "string", "default": "twosteps"},
                    "effect": {"type": "string", "default": "individual"}
                },
                "required": ["entity", "time", "outcome", "predictors"]
            }
        }
    },
    # ── Enquêtes (Phase 23 T23.2) ────────────────────────────────────
    {
        "type": "function",
        "function": {
            "name": "run_survey_mean",
            "description": (
                "Moyenne pondérée pour enquête via R (survey::svymean). "
                "Retourne l'effet de plan (deff) et produit HIGH_DESIGN_EFFECT "
                "si deff > 2. Accepte un domaine pour les sous-populations."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "variable": {"type": "string", "description": "Variable numérique"},
                    "variance_method": {
                        "type": "string",
                        "enum": ["taylor", "bootstrap", "jackknife"],
                        "default": "taylor",
                        "description": "Méthode de variance (Taylor, bootstrap ou jackknife par poids répliqués)",
                    },
                    "replicates": {
                        "type": ["integer", "null"],
                        "description": "Nombre de répliques (bootstrap ; optionnel pour jackknife)",
                    },
                    **_SURVEY_DESIGN_PROPERTIES,
                },
                "required": ["variable"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_survey_total",
            "description": (
                "Total pondéré pour enquête via R (survey::svytotal). "
                "Retourne l'effet de plan (deff) et produit HIGH_DESIGN_EFFECT "
                "si deff > 2. Accepte un domaine pour les sous-populations."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "variable": {"type": "string", "description": "Variable numérique"},
                    "variance_method": {
                        "type": "string",
                        "enum": ["taylor", "bootstrap", "jackknife"],
                        "default": "taylor",
                        "description": "Méthode de variance (Taylor, bootstrap ou jackknife par poids répliqués)",
                    },
                    "replicates": {
                        "type": ["integer", "null"],
                        "description": "Nombre de répliques (bootstrap ; optionnel pour jackknife)",
                    },
                    **_SURVEY_DESIGN_PROPERTIES,
                },
                "required": ["variable"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_survey_proportion",
            "description": (
                "Proportion pondérée pour enquête via R (survey::svymean sur "
                "indicatrice). Retourne l'effet de plan (deff) et produit "
                "HIGH_DESIGN_EFFECT si deff > 2. Accepte un domaine."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "variable": {"type": "string", "description": "Variable binaire ou catégorielle"},
                    "level": {
                        "type": ["string", "number", "boolean", "null"],
                        "description": "Modalité dont on estime la proportion (défaut : 1 pour binaire 0/1)",
                    },
                    "variance_method": {
                        "type": "string",
                        "enum": ["taylor", "bootstrap", "jackknife"],
                        "default": "taylor",
                        "description": "Méthode de variance (Taylor, bootstrap ou jackknife par poids répliqués)",
                    },
                    "replicates": {
                        "type": ["integer", "null"],
                        "description": "Nombre de répliques (bootstrap ; optionnel pour jackknife)",
                    },
                    **_SURVEY_DESIGN_PROPERTIES,
                },
                "required": ["variable"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_survey_crosstab",
            "description": (
                "Proportions croisées pondérées par cellule via R (survey). "
                "Retourne l'effet de plan (deff) et produit HIGH_DESIGN_EFFECT "
                "si deff > 2. Accepte un domaine."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "row_variable": {"type": "string", "description": "Variable catégorielle en lignes"},
                    "col_variable": {"type": "string", "description": "Variable catégorielle en colonnes"},
                    "variance_method": {
                        "type": "string",
                        "enum": ["taylor", "bootstrap", "jackknife"],
                        "default": "taylor",
                        "description": "Méthode de variance (Taylor, bootstrap ou jackknife par poids répliqués)",
                    },
                    "replicates": {
                        "type": ["integer", "null"],
                        "description": "Nombre de répliques (bootstrap ; optionnel pour jackknife)",
                    },
                    **_SURVEY_DESIGN_PROPERTIES,
                },
                "required": ["row_variable", "col_variable"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_survey_glm",
            "description": (
                "Modèle linéaire généralisé pour enquête via R "
                "(survey::svyglm), tenant compte du plan de sondage. "
                "Familles : gaussian, binomial, quasibinomial, poisson, "
                "quasipoisson, gamma, inverse.gaussian."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "outcome": {"type": "string", "description": "Variable réponse"},
                    "predictors": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "description": "Variables explicatives",
                    },
                    "family": {
                        "type": "string",
                        "default": "gaussian",
                        "description": "Famille GLM",
                    },
                    "weight": _SURVEY_DESIGN_PROPERTIES["weight"],
                    "strata": _SURVEY_DESIGN_PROPERTIES["strata"],
                    "cluster": _SURVEY_DESIGN_PROPERTIES["cluster"],
                    "fpc": _SURVEY_DESIGN_PROPERTIES["fpc"],
                    "nest": _SURVEY_DESIGN_PROPERTIES["nest"],
                },
                "required": ["outcome", "predictors"],
            },
        },
    },
    # ── Biais de publication / méta-régression (Phase 23 T23.7) ──────
    {
        "type": "function",
        "function": {
            "name": "run_egger_test",
            "description": "Test d'Egger (asymétrie du funnel plot) via R metafor::regtest. Avertit si < 10 études.",
            "parameters": {
                "type": "object",
                "properties": {
                    "effect": {"type": "string"},
                    "variance": {"type": ["string", "null"]},
                    "se": {"type": ["string", "null"]},
                    "study_labels": {"type": "string"},
                    "method": {"type": "string", "default": "REML"},
                },
                "required": ["effect", "study_labels"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_trim_and_fill",
            "description": "Trim-and-fill (biais de publication) via R metafor::trimfill. Avertit si < 10 études.",
            "parameters": {
                "type": "object",
                "properties": {
                    "effect": {"type": "string"},
                    "variance": {"type": ["string", "null"]},
                    "se": {"type": ["string", "null"]},
                    "study_labels": {"type": "string"},
                    "method": {"type": "string", "default": "REML"},
                },
                "required": ["effect", "study_labels"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_meta_regression",
            "description": "Méta-régression avec modérateurs via R metafor::rma(mods=...). Avertit si < 10 études.",
            "parameters": {
                "type": "object",
                "properties": {
                    "effect": {"type": "string"},
                    "moderators": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                    "variance": {"type": ["string", "null"]},
                    "se": {"type": ["string", "null"]},
                    "study_labels": {"type": "string"},
                    "method": {"type": "string", "default": "REML"},
                },
                "required": ["effect", "moderators", "study_labels"],
            },
        },
    },
    # ── Méta-analyse (Phase 23 T23.6) ────────────────────────────────
    {
        "type": "function",
        "function": {
            "name": "run_meta_analysis",
            "description": (
                "Méta-analyse à effets fixes ou aléatoires. Effet fixe et "
                "DerSimonian-Laird via statsmodels ; REML/autres via R (metafor::rma). "
                "Retourne effet combiné, I², τ², Q et HIGH_HETEROGENEITY si I² > 75 %."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "effect": {"type": "string", "description": "Colonne des tailles d'effet"},
                    "variance": {"type": ["string", "null"], "description": "Colonne des variances (ou null si se fourni)"},
                    "se": {"type": ["string", "null"], "description": "Colonne des erreurs standard (ou null si variance fournie)"},
                    "study_labels": {"type": "string", "description": "Colonne des identifiants d'étude"},
                    "model": {"type": "string", "enum": ["fixed", "random"], "default": "random"},
                    "method": {"type": "string", "default": "REML", "description": "FE/DL (Python) ou REML/PM/ML/EB/HS/SJ/HE/GENQ (R metafor)"},
                },
                "required": ["effect", "study_labels"],
            },
        },
    },
    # ── Calibration des poids (Phase 23 T23.4) ───────────────────────
    {
        "type": "function",
        "function": {
            "name": "run_poststratification",
            "description": (
                "Post-stratification des poids d'enquête via R "
                "(survey::postStratify). Retourne le résumé des poids "
                "avant/après dans model_metrics['tables']['weights_summary']."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "strata_variables": {
                        "type": ["string", "array"],
                        "items": {"type": "string"},
                        "description": "Colonne(s) de post-stratification",
                    },
                    "population": {
                        "type": ["object", "array"],
                        "description": (
                            "Effectifs de population : objet {modalité: effectif} "
                            "pour une strate, ou liste d'enregistrements avec "
                            "les colonnes de strates et 'Freq'."
                        ),
                    },
                    "partial": {
                        "type": "boolean",
                        "default": False,
                        "description": "Ignorer les strates absentes de l'échantillon",
                    },
                    "weight": _SURVEY_DESIGN_PROPERTIES["weight"],
                    "strata": _SURVEY_DESIGN_PROPERTIES["strata"],
                    "cluster": _SURVEY_DESIGN_PROPERTIES["cluster"],
                    "fpc": _SURVEY_DESIGN_PROPERTIES["fpc"],
                    "nest": _SURVEY_DESIGN_PROPERTIES["nest"],
                },
                "required": ["strata_variables", "population"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_raking",
            "description": (
                "Calibration des poids par raking (marges itératives) via R "
                "(survey::rake). Les totaux des marges doivent être égaux."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "margins": {
                        "type": "object",
                        "description": (
                            "Dictionnaire {variable: {modalité: total_population}}"
                        ),
                    },
                    "max_iterations": {
                        "type": "integer",
                        "default": 10,
                        "description": "Nombre maximal d'itérations",
                    },
                    "epsilon": {
                        "type": "number",
                        "default": 1.0,
                        "description": "Tolérance de convergence",
                    },
                    "weight": _SURVEY_DESIGN_PROPERTIES["weight"],
                    "strata": _SURVEY_DESIGN_PROPERTIES["strata"],
                    "cluster": _SURVEY_DESIGN_PROPERTIES["cluster"],
                    "fpc": _SURVEY_DESIGN_PROPERTIES["fpc"],
                    "nest": _SURVEY_DESIGN_PROPERTIES["nest"],
                },
                "required": ["margins"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_calibration",
            "description": (
                "Calibration générale des poids d'enquête sur variables "
                "auxiliaires numériques via R (survey::calibrate)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "variables": {
                        "type": ["string", "array"],
                        "items": {"type": "string"},
                        "description": "Variable(s) auxiliaire(s) numérique(s)",
                    },
                    "population_totals": {
                        "type": "object",
                        "description": "Dictionnaire {variable: total_population}",
                    },
                    "method": {
                        "type": "string",
                        "enum": ["linear", "raking", "logit"],
                        "default": "linear",
                        "description": "Méthode de calibration",
                    },
                    "population_size": {
                        "type": ["number", "null"],
                        "description": "Taille de population cible (défaut : somme des poids initiaux)",
                    },
                    "bounds": {
                        "type": ["array", "null"],
                        "items": {"type": "number"},
                        "minItems": 2,
                        "maxItems": 2,
                        "description": "Bornes multiplicatives pour la méthode logit",
                    },
                    "max_iterations": {
                        "type": "integer",
                        "default": 50,
                        "description": "Nombre maximal d'itérations",
                    },
                    "epsilon": {
                        "type": "number",
                        "default": 1e-7,
                        "description": "Tolérance de convergence",
                    },
                    "weight": _SURVEY_DESIGN_PROPERTIES["weight"],
                    "strata": _SURVEY_DESIGN_PROPERTIES["strata"],
                    "cluster": _SURVEY_DESIGN_PROPERTIES["cluster"],
                    "fpc": _SURVEY_DESIGN_PROPERTIES["fpc"],
                    "nest": _SURVEY_DESIGN_PROPERTIES["nest"],
                },
                "required": ["variables", "population_totals"],
            },
        },
    },
    # ── Rapports (Phase 4) ───────────────────────────────────────────
    {
        "type": "function",
        "function": {
            "name": "generate_report",
            "description": (
                "Génère un rapport à partir d'un AnalysisResult. "
                "Formats supportés : HTML, Markdown."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "output_format": {
                        "type": "string",
                        "enum": ["html", "markdown"],
                        "description": "Format de sortie du rapport.",
                    },
                },
                "required": ["output_format"],
            },
        },
    },
]

# Liste des noms d'outils reconnus (pour les messages d'erreur)
_AVAILABLE_TOOLS = [schema["function"]["name"] for schema in TOOL_SCHEMAS]

# Liste des outils qui nécessitent impérativement un DataFrame
_TOOLS_REQUIRING_DF = [
    "run_chi_square",
    "run_t_test",
    "run_anova",
    "run_linear_regression",
    "run_logistic_regression",
    "run_multinomial_logistic_regression",
    "run_firth_logistic",
    "check_multicollinearity",
    "check_sample_size",
    "run_kaplan_meier",
    "run_logrank_test",
    "run_cox_ph",
    "run_aft",
    "run_cumulative_incidence",
    "run_weibull_reliability",
    "run_cox_frailty",
    "run_stl_decomposition",
    "run_holt_winters",
    "run_adf_test",
    "run_kpss_test",
    "run_cointegration_test",
    "run_granger_causality",
    "run_arima",
    "run_var",
    "run_vecm",
    "run_garch",
    "run_local_level_model",
    "run_unobserved_components",
    "run_forecast_series",
    "run_backtest",
    "run_panel_fixed_effects",
    "run_panel_random_effects",
    "run_first_difference",
    "run_hausman_test",
    "run_iv_2sls",
    "run_iv_liml",
    "run_iv_gmm",
    "run_tobit",
    "run_heckman",
    "run_dynamic_panel_gmm",
    "run_survey_mean",
    "run_survey_total",
    "run_survey_proportion",
    "run_survey_crosstab",
    "run_survey_glm",
    "run_poststratification",
    "run_raking",
    "run_calibration",
    "run_meta_analysis",
    "run_egger_test",
    "run_trim_and_fill",
    "run_meta_regression",
]


def _validate_survival_roles_if_available(
    data_dictionary: Any | None,
    required_roles: dict[str, str | tuple[str, ...]],
) -> None:
    """Valide les rôles de survie lorsque l'appelant fournit un dictionnaire."""
    if data_dictionary is None:
        return
    from app.survival.validation import validate_survival_roles

    validate_survival_roles(data_dictionary, required_roles)


# ──────────────────────────────────────────────────────────────────────
# Point d'entrée unique pour l'exécution d'outils
# ──────────────────────────────────────────────────────────────────────
def execute_tool(
    name: str,
    arguments: dict[str, Any],
    df: pd.DataFrame | None = None,
    result: AnalysisResult | None = None,
    data_dictionary: Any | None = None,
) -> AnalysisResult | str | list:
    """Route vers la bonne fonction selon le nom de l'outil.

    C'est le SEUL point d'entrée par lequel l'AI Layer déclenche un calcul.
    Le LLM ne manipule que des noms de variables, jamais les données elles-mêmes.

    Args:
        name: Nom de l'outil (ex: 'run_linear_regression', 'generate_report').
        arguments: Dictionnaire des arguments structurés selon TOOL_SCHEMAS.
        df: DataFrame contenant les données (requis pour les outils statistiques).
        result: AnalysisResult (requis pour generate_report).
        data_dictionary: Dictionnaire de données (optionnel, pour contexte).

    Returns:
        AnalysisResult pour les méthodes statistiques,
        str pour generate_report,
        list pour les checks de diagnostics.

    Raises:
        ValueError: Si l'outil est inconnu ou si les arguments requis sont manquants.
    """
    # ── Garde 1 : outils nécessitant un DataFrame ────────────────────
    if df is None and name in _TOOLS_REQUIRING_DF:
        raise ValueError("L'outil nécessite un DataFrame")

    # ── Garde 2 : generate_report nécessite un AnalysisResult ─────────
    if name == "generate_report" and result is None:
        raise ValueError("L'outil nécessite un AnalysisResult")

    # ── Rapports (Phase 4) ───────────────────────────────────────────
    if name == "generate_report":
        from app.reports.generator import generate_report

        assert result is not None
        output_format = arguments.get("output_format", "html")
        return generate_report(result=result, output_format=output_format)

    if df is None:
        raise ValueError(
            f"Outil '{name}' non reconnu. "
            f"Outils disponibles : {', '.join(_AVAILABLE_TOOLS)}"
        )

    # ── Tests classiques (Phase 3) ───────────────────────────────────
    if name == "run_chi_square":
        from app.statistics.tests_classiques import run_chi_square

        return run_chi_square(
            df=df,
            var1=arguments["var1"],
            var2=arguments["var2"],
        )

    if name == "run_t_test":
        from app.statistics.tests_classiques import run_t_test

        return run_t_test(
            df=df,
            outcome=arguments["outcome"],
            group=arguments["group"],
        )

    if name == "run_anova":
        from app.statistics.tests_classiques import run_anova

        return run_anova(
            df=df,
            outcome=arguments["outcome"],
            group=arguments["group"],
        )

    # ── Régressions (Phases 3 et 6) ──────────────────────────────────
    if name in ["run_linear_regression", "linear_regression"]:
        from app.statistics.regression import run_linear_regression

        return run_linear_regression(
            df=df,
            outcome=arguments["outcome"],
            predictors=arguments["predictors"],
        )

    if name in ["run_logistic_regression", "logistic_regression"]:
        from app.statistics.regression import run_logistic_regression

        return run_logistic_regression(
            df=df,
            outcome=arguments["outcome"],
            predictors=arguments["predictors"],
            reference_category=arguments.get("reference_category"),
        )

    if name == "run_multinomial_logistic_regression":
        from app.statistics.regression import run_multinomial_logistic_regression

        return run_multinomial_logistic_regression(
            df=df,
            outcome=arguments["outcome"],
            predictors=arguments["predictors"],
        )

    if name == "run_firth_logistic":
        from app.statistics.regression import run_firth_logistic

        return run_firth_logistic(
            df=df,
            outcome=arguments["outcome"],
            predictors=arguments["predictors"],
        )

    # ── Diagnostics (Phase 5) ────────────────────────────────────────
    if name == "check_multicollinearity":
        from app.diagnostics.checks import check_multicollinearity

        return check_multicollinearity(
            df=df,
            predictors=arguments["predictors"],
        )

    if name == "check_sample_size":
        from app.diagnostics.checks import check_sample_size

        return check_sample_size(
            df=df,
            method=arguments["method"],
            n_predictors=arguments["n_predictors"],
        )

    # ── Survie et fiabilité (Phase 21) ───────────────────────────────
    if name == "run_kaplan_meier":
        from app.survival.km import run_kaplan_meier

        duration = arguments["duration"]
        event = arguments["event"]
        _validate_survival_roles_if_available(
            data_dictionary, {duration: "duration", event: "event"}
        )
        return run_kaplan_meier(
            df=df,
            duration=duration,
            event=event,
            group=arguments.get("group"),
            confidence_level=arguments.get("confidence_level", 0.95),
        )

    if name == "run_logrank_test":
        from app.survival.km import run_logrank_test

        duration = arguments["duration"]
        event = arguments["event"]
        _validate_survival_roles_if_available(
            data_dictionary, {duration: "duration", event: "event"}
        )
        return run_logrank_test(
            df=df,
            duration=duration,
            event=event,
            group=arguments["group"],
        )

    if name == "run_cox_ph":
        from app.survival.cox import run_cox_ph

        duration = arguments["duration"]
        event = arguments["event"]
        _validate_survival_roles_if_available(
            data_dictionary, {duration: "duration", event: "event"}
        )
        return run_cox_ph(
            df=df,
            duration=duration,
            event=event,
            predictors=arguments["predictors"],
            strata=arguments.get("strata"),
            entry=arguments.get("entry"),
            penalizer=arguments.get("penalizer", 0.0),
        )

    if name == "run_aft":
        from app.survival.aft import run_aft

        duration = arguments["duration"]
        event = arguments["event"]
        _validate_survival_roles_if_available(
            data_dictionary, {duration: "duration", event: "event"}
        )
        return run_aft(
            df=df,
            duration=duration,
            event=event,
            predictors=arguments["predictors"],
            distribution=arguments.get("distribution", "weibull"),
            penalizer=arguments.get("penalizer", 0.0),
        )

    if name == "run_cumulative_incidence":
        from app.survival.competing import run_cumulative_incidence

        duration = arguments["duration"]
        event_type = arguments["event_type"]
        _validate_survival_roles_if_available(
            data_dictionary,
            {duration: "duration", event_type: ("event", "event_type")},
        )
        return run_cumulative_incidence(
            df=df,
            duration=duration,
            event_type=event_type,
            event_of_interest=arguments["event_of_interest"],
            group=arguments.get("group"),
        )

    if name == "run_weibull_reliability":
        from app.survival.reliability import run_weibull_reliability

        duration = arguments["duration"]
        event = arguments["event"]
        _validate_survival_roles_if_available(
            data_dictionary, {duration: "duration", event: "event"}
        )
        return run_weibull_reliability(
            df=df,
            duration=duration,
            event=event,
            confidence_level=arguments.get("confidence_level", 0.95),
        )

    if name == "run_cox_frailty":
        from app.survival.frailty import run_cox_frailty

        duration = arguments["duration"]
        event = arguments["event"]
        _validate_survival_roles_if_available(
            data_dictionary, {duration: "duration", event: "event"}
        )
        return run_cox_frailty(
            df=df,
            duration=duration,
            event=event,
            predictors=arguments["predictors"],
            cluster=arguments["cluster"],
            entry=arguments.get("entry"),
        )

    # ── Séries temporelles (Phase 22) ────────────────────────────────
    if name == "run_stl_decomposition":
        from app.timeseries.decomposition import run_stl_decomposition

        return run_stl_decomposition(
            df=df,
            time=arguments["time"],
            value=arguments["value"],
            period=arguments["period"],
        )

    if name == "run_holt_winters":
        from app.timeseries.decomposition import run_holt_winters

        return run_holt_winters(
            df=df,
            time=arguments["time"],
            value=arguments["value"],
            seasonal_periods=arguments.get("seasonal_periods"),
            trend=arguments.get("trend", "add"),
            seasonal=arguments.get("seasonal", "add"),
        )

    if name == "run_adf_test":
        from app.timeseries.stationarity import run_adf_test

        return run_adf_test(
            df=df,
            time=arguments["time"],
            value=arguments["value"],
            regression=arguments.get("regression", "c"),
            maxlag=arguments.get("maxlag"),
            autolag=arguments.get("autolag", "AIC"),
        )

    if name == "run_kpss_test":
        from app.timeseries.stationarity import run_kpss_test

        return run_kpss_test(
            df=df,
            time=arguments["time"],
            value=arguments["value"],
            regression=arguments.get("regression", "c"),
            nlags=arguments.get("nlags", "auto"),
        )

    if name == "run_cointegration_test":
        from app.timeseries.stationarity import run_cointegration_test

        return run_cointegration_test(
            df=df,
            time=arguments["time"],
            variables=arguments["variables"],
            method=arguments.get("method", "auto"),
            trend=arguments.get("trend", "c"),
            maxlag=arguments.get("maxlag"),
            autolag=arguments.get("autolag", "aic"),
            k_ar_diff=arguments.get("k_ar_diff", 1),
        )

    if name == "run_granger_causality":
        from app.timeseries.stationarity import run_granger_causality

        return run_granger_causality(
            df=df,
            time=arguments["time"],
            cause=arguments["cause"],
            effect=arguments["effect"],
            max_lag=arguments["max_lag"],
        )

    if name == "run_arima":
        from app.timeseries.arima import run_arima

        return run_arima(
            df=df,
            time=arguments["time"],
            value=arguments["value"],
            order=arguments.get("order"),
            seasonal_order=arguments.get("seasonal_order"),
            exog=arguments.get("exog"),
        )

    if name == "run_var":
        from app.timeseries.var import run_var

        return run_var(
            df=df,
            time=arguments["time"],
            variables=arguments["variables"],
            max_lag=arguments["max_lag"],
        )

    if name == "run_vecm":
        from app.timeseries.var import run_vecm

        return run_vecm(
            df=df,
            time=arguments["time"],
            variables=arguments["variables"],
            coint_rank=arguments["coint_rank"],
            k_ar_diff=arguments["k_ar_diff"],
        )

    if name == "run_garch":
        from app.timeseries.garch import run_garch

        return run_garch(
            df=df,
            time=arguments["time"],
            value=arguments["value"],
            p=arguments.get("p", 1),
            q=arguments.get("q", 1),
            mean=arguments.get("mean", "Constant"),
            dist=arguments.get("dist", "normal"),
        )

    if name == "run_local_level_model":
        from app.timeseries.statespace import run_local_level_model

        return run_local_level_model(
            df=df,
            time=arguments["time"],
            value=arguments["value"],
        )

    if name == "run_unobserved_components":
        from app.timeseries.statespace import run_unobserved_components

        return run_unobserved_components(
            df=df,
            time=arguments["time"],
            value=arguments["value"],
            level=arguments.get("level", "local level"),
            trend=arguments.get("trend", False),
            seasonal=arguments.get("seasonal"),
        )

    if name == "run_forecast_series":
        from app.timeseries.forecast import forecast_series

        return forecast_series(
            {
                "df": df,
                "time": arguments["time"],
                "value": arguments["value"],
                "model": arguments.get("model", "arima"),
                "model_params": arguments.get("model_params"),
            },
            horizon=arguments.get("horizon", 12),
        )

    if name == "run_backtest":
        from app.timeseries.forecast import run_backtest

        return run_backtest(
            df=df,
            time=arguments["time"],
            value=arguments["value"],
            model=arguments["model"],
            initial_window=arguments["initial_window"],
            horizon=arguments["horizon"],
            step=arguments["step"],
            model_params=arguments.get("model_params"),
        )

    if name == "run_panel_fixed_effects":
        from app.econometrics.panel import run_panel_fixed_effects

        return run_panel_fixed_effects(
            df=df,
            entity=arguments["entity"],
            time=arguments["time"],
            outcome=arguments["outcome"],
            predictors=arguments["predictors"],
            cov_type=arguments.get("cov_type", "unadjusted"),
            cluster_entity=bool(arguments.get("cluster_entity", False)),
        )

    if name == "run_panel_random_effects":
        from app.econometrics.panel import run_panel_random_effects

        return run_panel_random_effects(
            df=df,
            entity=arguments["entity"],
            time=arguments["time"],
            outcome=arguments["outcome"],
            predictors=arguments["predictors"],
            cov_type=arguments.get("cov_type", "unadjusted"),
            cluster_entity=bool(arguments.get("cluster_entity", False)),
        )

    if name == "run_first_difference":
        from app.econometrics.panel import run_first_difference

        return run_first_difference(
            df=df,
            entity=arguments["entity"],
            time=arguments["time"],
            outcome=arguments["outcome"],
            predictors=arguments["predictors"],
            cov_type=arguments.get("cov_type", "unadjusted"),
            cluster_entity=bool(arguments.get("cluster_entity", False)),
        )

    if name == "run_hausman_test":
        from app.econometrics.panel import run_hausman_test

        return run_hausman_test(
            df=df,
            entity=arguments["entity"],
            time=arguments["time"],
            outcome=arguments["outcome"],
            predictors=arguments["predictors"],
        )

    if name == "run_iv_2sls":
        from app.econometrics.iv import run_iv_2sls
        return run_iv_2sls(
            df=df,
            outcome=arguments["outcome"],
            endogenous=arguments["endogenous"],
            instruments=arguments["instruments"],
            exogenous=arguments.get("exogenous"),
            cov_type=arguments.get("cov_type", "robust"),
            add_constant=bool(arguments.get("add_constant", True)),
        )

    if name == "run_iv_liml":
        from app.econometrics.iv import run_iv_liml
        return run_iv_liml(
            df=df,
            outcome=arguments["outcome"],
            endogenous=arguments["endogenous"],
            instruments=arguments["instruments"],
            exogenous=arguments.get("exogenous"),
            cov_type=arguments.get("cov_type", "robust"),
            add_constant=bool(arguments.get("add_constant", True)),
        )

    if name == "run_iv_gmm":
        from app.econometrics.iv import run_iv_gmm
        return run_iv_gmm(
            df=df,
            outcome=arguments["outcome"],
            endogenous=arguments["endogenous"],
            instruments=arguments["instruments"],
            exogenous=arguments.get("exogenous"),
            cov_type=arguments.get("cov_type", "robust"),
            add_constant=bool(arguments.get("add_constant", True)),
        )

    if name == "run_tobit":
        from app.econometrics.r_models import run_tobit
        return run_tobit(
            df=df,
            outcome=arguments["outcome"],
            predictors=arguments["predictors"],
            left=float(arguments.get("left", 0.0)),
            right=arguments.get("right"),
        )

    if name == "run_heckman":
        from app.econometrics.r_models import run_heckman
        return run_heckman(
            df=df,
            selection_outcome=arguments["selection_outcome"],
            selection_predictors=arguments["selection_predictors"],
            outcome=arguments["outcome"],
            outcome_predictors=arguments["outcome_predictors"],
            method=arguments.get("method", "2step"),
        )

    if name == "run_dynamic_panel_gmm":
        from app.econometrics.r_models import run_dynamic_panel_gmm
        return run_dynamic_panel_gmm(
            df=df,
            entity=arguments["entity"],
            time=arguments["time"],
            outcome=arguments["outcome"],
            predictors=arguments.get("predictors", []),
            lags=int(arguments.get("lags", 1)),
            transformation=arguments.get("transformation", "d"),
            model=arguments.get("model", "twosteps"),
            effect=arguments.get("effect", "individual"),
        )

    # ── Enquêtes (Phase 23 T23.2) ────────────────────────────────────
    if name in {
        "run_survey_mean",
        "run_survey_total",
        "run_survey_proportion",
        "run_survey_crosstab",
    }:
        from app.survey.design import SurveyDesign

        survey_design = SurveyDesign(
            weight=arguments.get("weight"),
            strata=arguments.get("strata"),
            cluster=arguments.get("cluster"),
            fpc=arguments.get("fpc"),
            nest=bool(arguments.get("nest", False)),
            domain=arguments.get("domain"),
        )
        variance_method = arguments.get("variance_method", "taylor")
        replicates = arguments.get("replicates")
        if name == "run_survey_mean":
            from app.survey.estimates import run_survey_mean

            return run_survey_mean(
                df=df,
                design=survey_design,
                variable=arguments["variable"],
                domain=arguments.get("domain"),
                variance_method=variance_method,
                replicates=replicates,
            )
        if name == "run_survey_total":
            from app.survey.estimates import run_survey_total

            return run_survey_total(
                df=df,
                design=survey_design,
                variable=arguments["variable"],
                domain=arguments.get("domain"),
                variance_method=variance_method,
                replicates=replicates,
            )
        if name == "run_survey_proportion":
            from app.survey.estimates import run_survey_proportion

            return run_survey_proportion(
                df=df,
                design=survey_design,
                variable=arguments["variable"],
                level=arguments.get("level"),
                domain=arguments.get("domain"),
                variance_method=variance_method,
                replicates=replicates,
            )
        from app.survey.estimates import run_survey_crosstab

        return run_survey_crosstab(
            df=df,
            design=survey_design,
            row_variable=arguments["row_variable"],
            col_variable=arguments["col_variable"],
            domain=arguments.get("domain"),
            variance_method=variance_method,
            replicates=replicates,
        )

    if name == "run_survey_glm":
        from app.survey.design import SurveyDesign
        from app.survey.models import run_survey_glm

        survey_design = SurveyDesign(
            weight=arguments.get("weight"),
            strata=arguments.get("strata"),
            cluster=arguments.get("cluster"),
            fpc=arguments.get("fpc"),
            nest=bool(arguments.get("nest", False)),
        )
        return run_survey_glm(
            df=df,
            design=survey_design,
            outcome=arguments["outcome"],
            predictors=arguments["predictors"],
            family=arguments.get("family", "gaussian"),
        )

    # ── Biais de publication / méta-régression (Phase 23 T23.7) ──────
    if name == "run_egger_test":
        from app.meta.bias import run_egger_test
        return run_egger_test(df=df, effect=arguments["effect"], variance=arguments.get("variance"), se=arguments.get("se"), study_labels=arguments["study_labels"], method=arguments.get("method", "REML"))
    if name == "run_trim_and_fill":
        from app.meta.bias import run_trim_and_fill
        return run_trim_and_fill(df=df, effect=arguments["effect"], variance=arguments.get("variance"), se=arguments.get("se"), study_labels=arguments["study_labels"], method=arguments.get("method", "REML"))
    if name == "run_meta_regression":
        from app.meta.bias import run_meta_regression
        return run_meta_regression(df=df, effect=arguments["effect"], moderators=arguments["moderators"], variance=arguments.get("variance"), se=arguments.get("se"), study_labels=arguments["study_labels"], method=arguments.get("method", "REML"))

    # ── Méta-analyse (Phase 23 T23.6) ────────────────────────────────
    if name == "run_meta_analysis":
        from app.meta.meta_analysis import run_meta_analysis

        return run_meta_analysis(
            df=df,
            effect=arguments["effect"],
            variance=arguments.get("variance"),
            se=arguments.get("se"),
            study_labels=arguments["study_labels"],
            model=arguments.get("model", "random"),
            method=arguments.get("method", "REML"),
        )

    # ── Calibration des poids (Phase 23 T23.4) ───────────────────────
    if name in {
        "run_poststratification",
        "run_raking",
        "run_calibration",
    }:
        from app.survey.calibration import (
            run_calibration,
            run_poststratification,
            run_raking,
        )
        from app.survey.design import SurveyDesign

        survey_design = SurveyDesign(
            weight=arguments.get("weight"),
            strata=arguments.get("strata"),
            cluster=arguments.get("cluster"),
            fpc=arguments.get("fpc"),
            nest=bool(arguments.get("nest", False)),
        )
        if name == "run_poststratification":
            return run_poststratification(
                df=df,
                design=survey_design,
                strata=arguments["strata_variables"],
                population=arguments["population"],
                partial=bool(arguments.get("partial", False)),
            )
        if name == "run_raking":
            return run_raking(
                df=df,
                design=survey_design,
                margins=arguments["margins"],
                max_iterations=int(arguments.get("max_iterations", 10)),
                epsilon=float(arguments.get("epsilon", 1.0)),
            )
        return run_calibration(
            df=df,
            design=survey_design,
            variables=arguments["variables"],
            population_totals=arguments["population_totals"],
            method=arguments.get("method", "linear"),
            population_size=arguments.get("population_size"),
            bounds=arguments.get("bounds"),
            max_iterations=int(arguments.get("max_iterations", 50)),
            epsilon=float(arguments.get("epsilon", 1e-7)),
        )

    # ── Fallback (outil inconnu) ─────────────────────────────────────
    raise ValueError(
        f"Outil '{name}' non reconnu. "
        f"Outils disponibles : {', '.join(_AVAILABLE_TOOLS)}"
    )