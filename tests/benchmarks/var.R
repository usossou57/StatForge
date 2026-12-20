#!/usr/bin/env Rscript
# Référence R pour T22.4 — Modèle VAR (vars::VAR).
# Rejouer depuis la racine du dépôt :
#   Rscript tests/benchmarks/var.R [fichier_json_de_sortie]
# Les valeurs sont stockées dans tests/benchmarks/var.json et ne sont
# jamais recalculées lors de l'exécution des tests (V2 §6.3).

suppressPackageStartupMessages(library(vars))
suppressPackageStartupMessages(library(jsonlite))

args <- commandArgs(trailingOnly = TRUE)
out_path <- if (length(args) >= 1) args[[1]] else "tests/benchmarks/var.json"

df <- read.csv("tests/benchmarks/data/timeseries_multivariate.csv")
variables <- c("cause", "effect")
y <- df[, variables]
p <- 2L
v <- vars::VAR(y, p = p, type = "const")

# ── Paramètres : clés alignées sur statsmodels (equation:regressor) ────────
# vars nomme les régresseurs "cause.l1", "effect.l1", ..., "const" ;
# statsmodels les nomme "L1.cause", "L1.effect", ..., "const".
map_regressor <- function(reg) {
  matched <- regmatches(reg, regexec("^(.+)\\.l([0-9]+)$", reg))[[1]]
  if (length(matched) == 3L) {
    return(sprintf("L%s.%s", matched[3], matched[2]))
  }
  reg
}

coefficients <- list()
standard_errors <- list()
p_values <- list()
coef_summary <- coef(v)
for (eq in names(coef_summary)) {
  table <- coef_summary[[eq]]
  for (reg in rownames(table)) {
    key <- paste0(eq, ":", map_regressor(reg))
    coefficients[[key]] <- unname(table[reg, "Estimate"])
    standard_errors[[key]] <- unname(table[reg, "Std. Error"])
    p_values[[key]] <- unname(table[reg, "Pr(>|t|)"])
  }
}

# ── Critères d'information et log-vraisemblance ────────────────────────────
log_likelihood <- as.numeric(logLik(v))
aic <- as.numeric(AIC(v))
bic <- as.numeric(BIC(v))

# ── Racines de la matrice compagnon (modules < 1 si stable) ─────────────────
roots_modulus <- sort(as.numeric(roots(v, modulus = TRUE)), decreasing = TRUE)

# ── Covariance résiduelle (degrés de liberté ajustés, comme summary(v)) ───
cov_res <- summary(v)$covres
covariance <- list()
for (row_name in rownames(cov_res)) {
  row_list <- list()
  for (col_name in colnames(cov_res)) {
    row_list[[col_name]] <- unname(cov_res[row_name, col_name])
  }
  covariance[[row_name]] <- row_list
}

# ── Diagnostics : Ljung-Box par équation et Portmanteau multivarié ──────────
residuals_v <- residuals(v)
n_eff <- nrow(residuals_v)
lags <- min(10L, max(1L, as.integer(n_eff %/% 5L)))
model_df <- length(variables) * p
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
portmanteau_test <- vars::serial.test(
  v,
  lags.pt = lags,
  type = "PT.asymptotic"
)
portmanteau <- list(
  statistic = unname(as.numeric(portmanteau_test$serial$statistic)),
  p_value = unname(as.numeric(portmanteau_test$serial$p.value)),
  df = unname(as.numeric(portmanteau_test$serial$parameter)),
  lags = lags
)

# ── Fonctions de réponse impulsionnelle (orthogonalisées et non) ────────────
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
    v,
    impulse = impulse_name,
    response = variables,
    n.ahead = n_ahead,
    ortho = TRUE,
    boot = FALSE
  )$irf[[impulse_name]]
  irf_non <- vars::irf(
    v,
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
  method_id = "var",
  dataset = "tests/benchmarks/data/timeseries_multivariate.csv",
  r_version = R.version.string,
  r_function = "vars::VAR",
  r_script = "tests/benchmarks/var.R",
  params = list(
    time = "date",
    variables = variables,
    max_lag = p
  ),
  expected = list(
    coefficients = coefficients,
    standard_errors = standard_errors,
    p_values = p_values,
    log_likelihood = log_likelihood,
    aic = aic,
    bic = bic,
    roots_modulus = roots_modulus,
    residual_covariance = covariance,
    ljung_box = ljung_box,
    portmanteau = portmanteau,
    irf_orthogonalized = irf_orthogonalized,
    irf_non_orthogonalized = irf_non_orthogonalized
  ),
  rtol = 1e-3,
  tolerance_rationale = paste(
    "Tolérance T22.11 pour VAR : rel=1e-3 sur les paramètres, justifiée par",
    "des implémentations différentes (statsmodels estime chaque équation par",
    "OLS avec les mêmes résidus ; vars::VAR utilise lm par équation). Les",
    "coefficients, erreurs standard, statistiques t et p-values de Student",
    "(df = n_eff - k*p - 1 = 113) concordent à mieux que 1e-6 dans ce jeu de",
    "données ; l'écart est de l'ordre de la précision flottante, très",
    "inférieur à la tolérance de 1e-3. Les critères AIC, BIC et la",
    "log-vraisemblance (définitions totales sur les 118 observations",
    "effectives) concordent à mieux que 1e-6. Les modules des racines de la",
    "matrice compagnon, la covariance résiduelle ajustée aux degrés de",
    "liberté, les tests de Ljung-Box par équation (Box.test, lag=10,",
    "fitdf=4) et le test de Portmanteau (serial.test lags.pt=10,",
    "PT.asymptotic) concordent à mieux que 1e-3. Les IRF orthogonalisées",
    "(Cholesky dans l'ordre cause, effect) et non orthogonalisées sur",
    "l'horizon 0 à 10 concordent à mieux que 1e-3."
  )
)

writeLines(
  toJSON(result, auto_unbox = TRUE, digits = NA, pretty = TRUE, null = "null"),
  out_path
)
