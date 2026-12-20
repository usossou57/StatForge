#!/usr/bin/env Rscript
# Référence R pour T22.4 — Modèle VECM (urca::ca.jo, cajorls, vars::vec2var).
# Rejouer depuis la racine du dépôt :
#   Rscript tests/benchmarks/vecm.R [fichier_json_de_sortie]
# Les valeurs sont stockées dans tests/benchmarks/vecm.json et ne sont
# jamais recalculées lors de l'exécution des tests (V2 §6.3).

suppressPackageStartupMessages(library(urca))
suppressPackageStartupMessages(library(vars))
suppressPackageStartupMessages(library(jsonlite))

args <- commandArgs(trailingOnly = TRUE)
out_path <- if (length(args) >= 1) args[[1]] else "tests/benchmarks/vecm.json"

df <- read.csv("tests/benchmarks/data/timeseries_multivariate.csv")
variables <- c("x", "y")
coint_rank <- 1L
k_ar_diff <- 1L
# urca::ca.jo spec="transitory" avec K = k_ar_diff + 1 et ecdet="none"
# correspond à statsmodels VECM(k_ar_diff=k_ar_diff, coint_rank=coint_rank,
# deterministic="co") : constante hors relation de cointégration.
z <- urca::ca.jo(
  as.matrix(df[, variables]),
  type = "trace",
  ecdet = "none",
  K = k_ar_diff + 1L,
  spec = "transitory"
)
cj <- urca::cajorls(z, r = coint_rank)
coefs <- coef(cj$rlm)
responses <- c("x.d", "y.d")
equations <- c("x", "y")

# ── Paramètres : alpha, beta, gamma et termes déterministes ────────────────
parameters <- list()
for (eq_index in seq_along(responses)) {
  response_name <- responses[[eq_index]]
  eq <- equations[[eq_index]]
  for (ect in seq_len(ncol(cj$beta))) {
    ect_name <- colnames(cj$beta)[[ect]]
    parameters[[sprintf("alpha:%s:%s", eq, ect_name)]] <-
      unname(coefs["ect1", response_name])
  }
}
for (ect in seq_len(ncol(cj$beta))) {
  ect_name <- colnames(cj$beta)[[ect]]
  for (row_name in rownames(cj$beta)) {
    variable <- sub("\\.l1$", "", row_name)
    parameters[[sprintf("beta:%s:%s", variable, ect_name)]] <-
      unname(cj$beta[row_name, ect])
  }
}
for (reg in rownames(coefs)) {
  matched <- regmatches(reg, regexec("^(.+)\\.dl([0-9]+)$", reg))[[1]]
  if (length(matched) == 3L) {
    var_name <- matched[[2]]
    lag <- matched[[3]]
    for (eq_index in seq_along(responses)) {
      eq <- equations[[eq_index]]
      key <- sprintf("gamma:%s:L%s.%s", eq, lag, var_name)
      parameters[[key]] <- unname(coefs[reg, responses[[eq_index]]])
    }
  }
}
for (eq_index in seq_along(responses)) {
  eq <- equations[[eq_index]]
  key <- sprintf("det:%s:const", eq)
  parameters[[key]] <- unname(coefs["constant", responses[[eq_index]]])
}

# Erreurs standard lm de R (documentation uniquement) : cajorls estime chaque
# équation par lm sur ect1 traité comme connu, avec variance résiduelle divisée
# par le nombre de degrés de liberté (n - 4 = 114). statsmodels VECM utilise
# l'estimateur du maximum de vraisemblance (division par T = 118) et des
# p-values asymptotiques normales ; ces erreurs ne sont donc pas comparées.
r_lm_standard_errors <- list()
for (eq_index in seq_along(responses)) {
  eq <- equations[[eq_index]]
  model <- summary(cj$rlm)[[eq_index]]
  stderr_table <- model$coefficients
  for (reg in rownames(stderr_table)) {
    matched <- regmatches(reg, regexec("^(.+)\\.dl([0-9]+)$", reg))[[1]]
    if (length(matched) == 3L) {
      key <- sprintf("gamma:%s:L%s.%s", eq, matched[[3]], matched[[2]])
    } else if (reg == "ect1") {
      key <- sprintf("alpha:%s:ect1", eq)
    } else {
      key <- sprintf("det:%s:const", eq)
    }
    r_lm_standard_errors[[key]] <- unname(stderr_table[reg, "Std. Error"])
  }
}

# ── Log-vraisemblance concentrée (Lütkepohl, formule gaussienne MLE) ───────
# urca::ca.jo n'expose pas de méthode logLik ; la vraisemblance concentrée
# est recalculée à partir des résidus de cajorls et de la covariance MLE
# Sigma = RSS / T. Cette valeur coïncide avec statsmodels VECMResults.llf.
residuals_v <- residuals(cj$rlm)
n_obs <- nrow(residuals_v)
n_vars <- ncol(residuals_v)
sigma_mle <- crossprod(residuals_v) / n_obs
log_likelihood <- -n_obs / 2 * (
  n_vars * log(2 * pi) +
    as.numeric(determinant(sigma_mle)$modulus) +
    n_vars
)

covariance <- list()
for (row_name in rownames(sigma_mle)) {
  row_list <- list()
  for (col_name in colnames(sigma_mle)) {
    row_list[[col_name]] <- unname(sigma_mle[row_name, col_name])
  }
  covariance[[row_name]] <- row_list
}

# ── Stabilité : valeurs propres de la matrice compagnon de vec2var ─────────
v2v <- vars::vec2var(z, r = coint_rank)
p_levels <- length(v2v$A)
k_vars <- nrow(v2v$A[[1]])
companion <- matrix(0, k_vars * p_levels, k_vars * p_levels)
companion[1:k_vars, ] <- do.call(cbind, v2v$A)
if (p_levels > 1L) {
  companion[(k_vars + 1):(k_vars * p_levels), 1:(k_vars * (p_levels - 1L))] <-
    diag(k_vars * (p_levels - 1L))
}
eigenvalues <- eigen(companion)$values
roots_modulus <- sort(Mod(eigenvalues), decreasing = TRUE)

# ── Diagnostic Ljung-Box par équation ──────────────────────────────────────
n_eff <- nrow(residuals_v)
lags <- min(10L, max(1L, as.integer(n_eff %/% 5L)))
model_df <- coint_rank + k_vars * k_ar_diff
if (lags <= model_df) {
  lags <- model_df + 1L
}
ljung_box <- list()
for (index in seq_along(variables)) {
  test <- stats::Box.test(
    residuals_v[, index],
    lag = lags,
    type = "Ljung-Box",
    fitdf = model_df
  )
  ljung_box[[variables[[index]]]] <- list(
    statistic = unname(as.numeric(test$statistic)),
    p_value = unname(as.numeric(test$p.value)),
    lags = lags,
    model_df = model_df
  )
}

# ── Fonctions de réponse impulsionnelle (vec2var + irf) ────────────────────
irf_by_response <- function(mat) {
  out <- list()
  for (response_name in colnames(mat)) {
    out[[response_name]] <- as.numeric(mat[, response_name])
  }
  out
}

n_ahead <- 10L
irf_orthogonalized <- list()
irf_non_orthogonalized <- list()
for (impulse_name in variables) {
  irf_orth <- vars::irf(
    v2v,
    impulse = impulse_name,
    response = variables,
    n.ahead = n_ahead,
    ortho = TRUE,
    boot = FALSE
  )$irf[[impulse_name]]
  irf_non <- vars::irf(
    v2v,
    impulse = impulse_name,
    response = variables,
    n.ahead = n_ahead,
    ortho = FALSE,
    boot = FALSE
  )$irf[[impulse_name]]
  irf_orthogonalized[[impulse_name]] <- irf_by_response(irf_orth)
  irf_non_orthogonalized[[impulse_name]] <- irf_by_response(irf_non)
}

result <- list(
  method_id = "vecm",
  dataset = "tests/benchmarks/data/timeseries_multivariate.csv",
  r_version = R.version.string,
  r_function = "urca::ca.jo",
  r_script = "tests/benchmarks/vecm.R",
  params = list(
    time = "date",
    variables = variables,
    coint_rank = coint_rank,
    k_ar_diff = k_ar_diff
  ),
  expected = list(
    parameters = parameters,
    log_likelihood = log_likelihood,
    roots_modulus = roots_modulus,
    residual_covariance_mle = covariance,
    ljung_box = ljung_box,
    irf_orthogonalized = irf_orthogonalized,
    irf_non_orthogonalized = irf_non_orthogonalized
  ),
  r_documentation = list(
    r_lm_standard_errors = r_lm_standard_errors,
    notes = c(
      "Les erreurs standard lm de cajorls ne sont pas comparées : cajorls",
      "traite ect1 comme connu et divise la variance résiduelle par les",
      "degrés de liberté (n - 4 = 114), tandis que statsmodels VECM utilise",
      "l'estimateur du maximum de vraisemblance (division par T = 118) et",
      "des p-values asymptotiques normales.",
      "Les modules des racines proviennent de la matrice compagnon de",
      "vec2var(z, r = coint_rank), construction documentée ; urca::ca.jo",
      "n'expose pas les racines du VECM sous forme VAR niveaux.",
      "La log-vraisemblance concentrée est recalculée depuis les résidus",
      "de cajorls (formule gaussienne MLE), urca::ca.jo n'ayant pas de",
      "méthode logLik."
    )
  ),
  rtol = 1e-3,
  tolerance_rationale = paste(
    "Tolérance T22.11 : rel=1e-3 sur les paramètres. urca::ca.jo",
    "(spec='transitory', ecdet='none', K=k_ar_diff+1=2) et cajorls",
    "sélectionnent le même espace de cointégration et la même normalisation",
    "beta que statsmodels VECM(..., deterministic='co') : beta est normalisé",
    "par beta[:coint_rank, :] = I et les signes sont fixés par cette",
    "normalisation. Les coefficients alpha, beta, gamma et les termes",
    "déterministes concordent à mieux que 1e-6 ; la log-vraisemblance",
    "concentrée (recalculée depuis les résidus de cajorls) et les modules",
    "des racines de la matrice compagnon (via vec2var) concordent à mieux",
    "que 1e-3. Les tests de Ljung-Box par équation (Box.test, lag=10,",
    "fitdf=3) et les IRF (orthogonalisées et non) sur l'horizon 0 à 10",
    "concordent à mieux que 1e-3. Les erreurs standard et p-values ne sont",
    "pas comparées directement en raison de conventions différentes",
    "(voir r_documentation)."
  )
)

writeLines(
  toJSON(result, auto_unbox = TRUE, digits = NA, pretty = TRUE, null = "null"),
  out_path
)
