# Catalogue des méthodes (généré)

> Généré depuis `app.statistics.registry.list_methods()`.

## Méthodes

| method_id | Famille | Label FR | Extra | Référence Python | Référence R | Hypothèses |
|---|---|---|---|---|---|---|
| chi_square | inference | Test du Khi-deux d'indépendance |  | scipy.stats.chi2_contingency | stats::chisq.test |  |
| t_test | inference | Test t de Student |  | scipy.stats.ttest_ind | stats::t.test |  |
| anova | inference | Analyse de variance (ANOVA) |  | scipy.stats.f_oneway | stats::aov |  |
| linear_regression | regression | Régression linéaire (OLS) |  | statsmodels.api.OLS | stats::lm |  |
| logistic_regression | regression | Régression logistique binaire |  | statsmodels.api.Logit | stats::glm |  |
| multinomial_logistic_regression | regression | Régression logistique multinomiale |  | statsmodels.api.MNLogit | nnet::multinom |  |
| firth_logistic | regression | Régression logistique de Firth |  | firth | logistf::logistf |  |
| compare_models | diagnostic | Comparaison de modèles (AIC/BIC/LRT) |  | statsmodels | stats::anova |  |
| run_correlation | descriptive | Matrice de corrélations |  | scipy.stats.pearsonr | cor / cor.test | Normalité bivariée (Pearson); Monotonie (Spearman/Kendall) |
| run_covariance | descriptive | Matrice de covariances |  | pandas.DataFrame.cov | cov | Aucune hypothèse spécifique |
| run_partial_correlation | descriptive | Corrélation partielle |  | scipy.stats.pearsonr sur résidus | ppcor::pcor | Linéarité; Normalité des résidus |
| frequency_table | descriptive | Tableau de fréquences |  | pandas.value_counts | table | Aucune hypothèse spécifique |
| summarize_variables | descriptive | Résumé descriptif étendu |  | pandas.describe | summary | Aucune hypothèse spécifique |
| cohens_d | inference | d de Cohen (deux échantillons) |  | app.statistics.effect_sizes.cohens_d | effsize::cohen.d | Indépendance; Normalité approximative |
| glmm_regression | mixed | Modèle Linéaire Généralisé à Effets Mixtes (GLMM) |  | lme4::glmer | lme4::glmer | Distribution de la famille spécifiée appropriée; Indépendance entre les groupes; Linéarité des prédicteurs fixes dans l'échelle du lien |
| adjust_p_values | inference | Correction de p-values multiples |  | statsmodels.stats.multitest.multipletests | p.adjust |  |
| tost_equivalence | inference | Test d'équivalence (TOST) |  | app.statistics.multiple_testing.run_tost_equivalence | TOST |  |
| non_inferiority | inference | Test de non-infériorité |  | app.statistics.multiple_testing.run_non_inferiority |  |  |
| run_normality_tests | diagnostic | Tests de normalité |  | scipy.stats.shapiro / normaltest / anderson | shapiro.test / nortest::ad.test | Variable numérique continue |
| detect_outliers | diagnostic | Détection d'outliers |  | numpy / scipy.stats | outliers::outlier / MVoutlier::pcout | Variables numériques; Normalité (z-score, Mahalanobis) |
| compute_power | inference | Puissance statistique |  | statsmodels.stats.power (compute_power) | power.t.test | Modèle statsmodels.stats.power |
| compute_sample_size | inference | Taille d'échantillon requise |  | statsmodels.stats.power (compute_sample_size) | power.t.test | Modèle statsmodels.stats.power |
| compute_detectable_effect | inference | Effet détectable |  | statsmodels.stats.power (compute_detectable_effect) | power.t.test | Modèle statsmodels.stats.power |
| gee_regression | longitudinal | Modèle GEE (Mesures Répétées) |  | statsmodels.genmod.generalized_estimating_equations.GEE | geepack::geeglm | Spécification correcte de la moyenne marginale; Indépendance entre sujets/groupes; Structure de corrélation de travail appropriée |
| probit_regression | regression | Régression Probit/Logit |  | statsmodels.formula.api.probit | stats::glm(family=binomial(link='probit')) | Indépendance des observations; Linéarité des log-odds/probits; Absence de multicolinéarité forte |
| poisson_regression | regression | Régression de Poisson |  | statsmodels.genmod.families.Poisson | stats::glm(family=poisson) | Indépendance des observations; Moyenne = variance (pas de surdispersion); Linéarité des prédicteurs dans le log |
| negative_binomial_regression | regression | Régression Binomiale Négative |  | statsmodels.api.NegativeBinomial | MASS::glm.nb | Indépendance des observations; Surdispersion présente (alpha > 0); Linéarité des prédicteurs dans le log |
| gamma_regression | regression | Régression Gamma |  | statsmodels.genmod.families.Gamma | stats::glm(family=Gamma(link='log')) | Indépendance des observations; Variable réponse strictement positive; Distribution Gamma appropriée |
| ordinal_regression | regression | Régression Logistique Ordinale |  | statsmodels.miscmodels.ordinal_model.OrderedModel | MASS::polr | Proportional odds assumption; Indépendance des observations; Catégories ordonnées de manière significative |
| mixed_effects_regression | mixed | Modèle Linéaire à Effets Mixtes (LMM) |  | statsmodels.formula.api.mixedlm | lme4::lmer | Normalité des effets aléatoires; Normalité des résidus; Homoscédasticité des résidus; Indépendance entre groupes |
| ridge_regression | regression | Régression Ridge (L2) |  | sklearn.linear_model.Ridge | MASS::lm.ridge | Linéarité de la relation; Homoscédasticité des résidus; Normalité des résidus; Absence de multicolinéarité extrême |
| lasso_regression | regression | Régression Lasso (L1) |  | sklearn.linear_model.Lasso | glmnet::glmnet | Linéarité de la relation; Homoscédasticité des résidus; Normalité des résidus |
| elastic_net_regression | regression | Régression Elastic Net (L1+L2) |  | sklearn.linear_model.ElasticNet | glmnet::glmnet | Linéarité de la relation; Homoscédasticité des résidus; Normalité des résidus |
| robust_regression | regression | Régression Robuste (RLM) |  | statsmodels.robust.robust_linear_model.RLM | MASS::rlm | Linéarité (robuste aux outliers); Indépendance; Homoscédasticité relative |
| polynomial_regression | regression | Régression Polynomiale |  | statsmodels.formula.api.ols | lm(y ~ poly(x, degree, raw=TRUE)) | Relation polynomiale; Indépendance; Homoscédasticité; Normalité des résidus |
| spline_regression | regression | Régression par Splines (B-splines) |  | patsy.bs + statsmodels.api.OLS | splines::ns() + lm | Relation lisse; Indépendance; Homoscédasticité; Normalité des résidus |
| bootstrap | inference | Bootstrap |  | app.statistics.resampling.run_bootstrap |  |  |
| permutation_test | inference | Test de permutation |  | app.statistics.resampling.run_permutation_test |  |  |
| simulate_power | inference | Puissance par simulation |  | app.statistics.resampling.simulate_power |  |  |
| ancova | inference | ANCOVA (analyse de covariance) |  | statsmodels.formula.api.ols + anova_lm(typ=2) | car::Anova(lm(...), type = 2) | Normalité des résidus; Homogénéité des variances; Homogénéité des pentes |
| manova | inference | MANOVA multivariée |  | statsmodels.multivariate.manova.MANOVA | summary(manova(...), test = "Pillai") | Normalité multivariée; Homogénéité des matrices de covariance |
| posthoc | inference | Tests post-hoc (Tukey, Games-Howell, Dunn) |  | statsmodels pairwise_tukeyhsd / pingouin | stats::TukeyHSD | Indépendance des observations; Égalité des variances (Tukey uniquement) |
| welch_anova | inference | Welch ANOVA |  | pingouin.welch_anova | stats::oneway.test(var.equal = FALSE) | Indépendance des observations; Ne suppose pas l'égalité des variances |
| repeated_measures_anova | inference | ANOVA à mesures répétées |  | pingouin.rm_anova | stats::aov(... + Error(subject/condition)) | Sphéricité (Mauchly); Normalité des différences; Données appariées |
| mann_whitney | inference | Test de Mann-Whitney U |  | scipy.stats.mannwhitneyu | stats::wilcox.test | Indépendance des observations; Distributions de même forme |
| wilcoxon_signed_rank | inference | Test de Wilcoxon signed-rank |  | scipy.stats.wilcoxon | stats::wilcox.test(..., paired=TRUE) | Différences symétriquement distribuées; Données appariées |
| kruskal_wallis | inference | Test de Kruskal-Wallis |  | scipy.stats.kruskal | stats::kruskal.test | Indépendance des observations; Distributions de même forme |
| friedman | inference | Test de Friedman |  | scipy.stats.friedmanchisquare | stats::friedman.test | Données appariées; Au moins 3 conditions |
| spearman_test | inference | Test de corrélation de Spearman |  | scipy.stats.spearmanr | stats::cor.test(..., method="spearman") | Relation monotone entre les variables |
| kendall_test | inference | Test de corrélation de Kendall |  | scipy.stats.kendalltau | stats::cor.test(..., method="kendall") | Relation monotone entre les variables |
| paired_t_test | inference | Test t pairé |  | scipy.stats.ttest_rel | t.test(..., paired=TRUE) | Différences normalement distribuées; Données appariées |
| welch_t_test | inference | Test t de Welch |  | scipy.stats.ttest_ind(equal_var=False) | t.test(..., var.equal=FALSE) | Indépendance des observations; Normalité dans chaque groupe; Ne suppose pas l'égalité des variances |
| one_sample_t_test | inference | Test t à un échantillon |  | scipy.stats.ttest_1samp | t.test(..., mu=mu0) | Échantillon normalement distribué |
| proportion_test | inference | Test de proportion |  | statsmodels.stats.proportion.proportions_ztest | prop.test, binom.test | Observations indépendantes; Effectifs suffisants pour l'approximation normale |
| fisher_exact | inference | Test exact de Fisher |  | scipy.stats.fisher_exact | fisher.test | Aucune hypothèse de distribution; Adapté aux petits effectifs |
| variance_test | inference | Test d'égalité des variances |  | scipy.stats.levene/bartlett/fligner | var.test, car::leveneTest | Indépendance des observations; Normalité (Bartlett) ou plus robuste (Levene, Fligner) |
| aft_regression | survival | Modèle AFT Paramétrique | survival | lifelines.WeibullAFTFitter / LogNormalAFTFitter / LogLogisticAFTFitter | survival::survreg | Distribution paramétrique correcte (Weibull/LogNormal/LogLogistic); Effets accélérateurs constants; Censure non-informative |
| aft | survival | Modèle AFT Paramétrique | survival | lifelines.WeibullAFTFitter / LogNormalAFTFitter / LogLogisticAFTFitter | survival::survreg | Distribution paramétrique correcte (Weibull/LogNormal/LogLogistic); Effets accélérateurs constants; Censure non-informative |
| competing_risks | survival | Risques Concurrents (Incidence Cumulative) | survival | lifelines.AalenJohansenFitter | cmprsk::cuminc | Risques concurrents mutuellement exclusifs; Censure indépendante; Indépendance des observations |
| cumulative_incidence | survival | Risques Concurrents (Incidence Cumulative) | survival | lifelines.AalenJohansenFitter | cmprsk::cuminc | Risques concurrents mutuellement exclusifs; Censure indépendante; Indépendance des observations |
| cox_ph | survival | Modèle de Cox (Risques Proportionnels) | survival | lifelines.CoxPHFitter | survival::coxph | Risques proportionnels (PH); Linéarité des log-hazards; Censure non-informative; Indépendance des observations |
| cox_frailty | survival | Modèle de Cox avec Frailty (via R) |  | survival::coxph + frailty() | survival::coxph | Risques proportionnels; Distribution gamma des frailties; Indépendance entre clusters; Censure non-informative |
| kaplan_meier | survival | Estimation de Kaplan-Meier | survival | lifelines.KaplanMeierFitter | survival::survfit | Censure indépendante; Risques proportionnels (pour log-rank); Temps de survie > 0 |
| logrank_test | survival | Test de Log-Rank | survival | lifelines.statistics.logrank_test | survival::survdiff | Censure indépendante; Risques proportionnels; Groupes indépendants |
| weibull_reliability | survival | Analyse de Fiabilité (Weibull) | survival | lifelines.WeibullFitter | survival::survreg (dist='weibull') | Distribution de Weibull appropriée; Censure à droite seulement; Unités identiques et indépendantes |
| arima | timeseries | Modèle ARIMA / SARIMA / SARIMAX |  | statsmodels.tsa.arima.model.ARIMA | forecast::Arima | Série indexée par une colonne datetime régulière; Fréquence constante déclarée (D, W, M, Q ou Y); Stationnarité obtenue par différenciation(s) d et D; Résidus standardisés sans autocorrélation (Ljung-Box) |
| stl_decomposition | timeseries | Décomposition STL d'une série temporelle |  | statsmodels.tsa.seasonal.STL | stats::stl | Série indexée par une colonne datetime régulière; Fréquence constante déclarée (D, W, M, Q ou Y); Saisonnalité de période entière connue |
| holt_winters | timeseries | Lissage exponentiel de Holt-Winters |  | statsmodels.tsa.holtwinters.ExponentialSmoothing | forecast::hw / stats::HoltWinters | Série indexée par une colonne datetime régulière; Fréquence constante déclarée (D, W, M, Q ou Y); Composante saisonnière de période connue si seasonal est activée |
| forecast_series | timeseries | Prévision de série temporelle |  | statsmodels / arch / app.timeseries |  | Série indexée par une colonne datetime régulière; Fréquence constante déclarée (D, W, M, Q ou Y); Modèle ajusté sur l'historique disponible uniquement |
| backtest_series | timeseries | Backtesting de série temporelle (origine glissante) |  | app.timeseries.forecast |  | Série indexée par une colonne datetime régulière; Fréquence constante déclarée (D, W, M, Q ou Y); Origine glissante : aucun usage de données futures |
| backtest | timeseries | Backtesting de série temporelle (origine glissante) |  | app.timeseries.forecast |  | Série indexée par une colonne datetime régulière; Fréquence constante déclarée (D, W, M, Q ou Y); Origine glissante : aucun usage de données futures |
| garch | timeseries | Modèle GARCH / ARCH de volatilité | timeseries | arch.univariate.arch_model | rugarch::ugarchfit | Série indexée par une colonne datetime régulière; Fréquence constante déclarée (D, W, M, Q ou Y); Variance conditionnelle positive et stationnaire (alpha + beta < 1); Résidus standardisés sans autocorrélation (Ljung-Box) |
| local_level_model | timeseries | Modèle de niveau local (espace d'état) |  | statsmodels.tsa.statespace.structural.UnobservedComponents | stats::StructTS | Série indexée par une colonne datetime régulière; Fréquence constante déclarée (D, W, M, Q ou Y); Niveau latent suivant une marche aléatoire; Résidus standardisés sans autocorrélation (Ljung-Box) |
| unobserved_components | timeseries | Composantes non observées (espace d'état / Kalman) |  | statsmodels.tsa.statespace.structural.UnobservedComponents | stats::StructTS | Série indexée par une colonne datetime régulière; Fréquence constante déclarée (D, W, M, Q ou Y); Structure niveau/tendance/saisonnalité correctement spécifiée; Résidus standardisés sans autocorrélation (Ljung-Box) |
| adf_test | timeseries | Test de racine unitaire d'Augmented Dickey-Fuller |  | statsmodels.tsa.stattools.adfuller | tseries::adf.test | Série indexée par une colonne datetime régulière; Fréquence constante déclarée (D, W, M, Q ou Y); Spécification déterministe (constante et/ou tendance) adaptée au processus |
| kpss_test | timeseries | Test de stationnarité KPSS |  | statsmodels.tsa.stattools.kpss | tseries::kpss.test | Série indexée par une colonne datetime régulière; Fréquence constante déclarée (D, W, M, Q ou Y); Hypothèse nulle de stationnarité au niveau ou autour d'une tendance |
| cointegration_test | timeseries | Test de cointégration (Engle-Granger / Johansen) |  | statsmodels.tsa.stattools.coint / statsmodels.tsa.vector_ar.vecm.coint_johansen | urca::ca.jo | Séries indexées par une colonne datetime régulière commune; Fréquence constante déclarée (D, W, M, Q ou Y); Séries intégrées d'ordre 1 (pour Engle-Granger bivarié) |
| granger_causality | timeseries | Test de causalité de Granger |  | statsmodels.tsa.stattools.grangercausalitytests | lmtest::grangertest | Séries indexées par une colonne datetime régulière commune; Fréquence constante déclarée (D, W, M, Q ou Y); Séries stationnaires ou correctement différenciées |
| var | timeseries | Modèle vectoriel autorégressif (VAR) |  | statsmodels.tsa.vector_ar.var_model.VAR | vars::VAR | Séries indexées par une colonne datetime régulière commune; Fréquence constante déclarée (D, W, M, Q ou Y); Séries non constantes et matrice de régresseurs de plein rang; Séries stationnaires (ou correctement différenciées) pour l'inférence usuelle; Résidus sans autocorrélation (Ljung-Box par équation); Orthogonalisation de Cholesky selon l'ordre des variables fourni |
| vecm | timeseries | Modèle vectoriel à correction d'erreur (VECM) |  | statsmodels.tsa.vector_ar.vecm.VECM | urca::ca.jo | Séries indexées par une colonne datetime régulière commune; Fréquence constante déclarée (D, W, M, Q ou Y); Séries intégrées d'ordre 1 et cointégrées au rang fourni; Rang de cointégration spécifié par l'utilisateur (non testé par run_vecm); Relation de long terme normalisée (beta[:coint_rank, :] = I); Résidus sans autocorrélation (Ljung-Box par équation) |

## Installation par extras

Utiliser `uv add --optional <extra> ...` selon le besoin (voir `pyproject.toml`).

## Limites connues

- Les performances dépendent de la taille des données (voir `docs/performance-limits.md`).
- Certaines méthodes nécessitent des dépendances optionnelles/R.

## Périmètre exclu

- Pas de deep learning, GPU, calcul distribué.
- Pas de certification scientifique/réglementaire automatique.
