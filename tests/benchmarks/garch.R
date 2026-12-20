#!/usr/bin/env Rscript
# Référence R pour T22.5 — Modèle GARCH(1,1) (rugarch::ugarchfit).
# Rejouer depuis la racine du dépôt :
#   R_LIBS=/tmp/opencode/Rlib Rscript tests/benchmarks/garch.R [fichier_json_de_sortie]
# Les valeurs sont stockées dans tests/benchmarks/garch.json et ne sont
# jamais recalculées lors de l'exécution des tests (V2 §6.3).

suppressPackageStartupMessages(library(rugarch))
suppressPackageStartupMessages(library(jsonlite))

args <- commandArgs(trailingOnly = TRUE)
out_path <- if (length(args) >= 1) args[[1]] else "tests/benchmarks/garch.json"

df <- read.csv("tests/benchmarks/data/timeseries_garch.csv")
y <- as.numeric(df$value)

spec <- ugarchspec(
  variance.model = list(model = "sGARCH", garchOrder = c(1, 1)),
  mean.model = list(armaOrder = c(0, 0), include.mean = TRUE),
  distribution.model = "norm"
)

fit <- ugarchfit(
  spec,
  data = y,
  fit.control = list(stationarity = 1, fixed.se = 0, scale = 0, rec.init = "all")
)

cf <- coef(fit)
se <- fit@fit$matcoef[, " Std. Error"]
names(se) <- rownames(fit@fit$matcoef)
pvalues <- fit@fit$matcoef[, "Pr(>|t|)"]
names(pvalues) <- rownames(fit@fit$matcoef)

result <- list(
  method_id = "garch",
  dataset = "tests/benchmarks/data/timeseries_garch.csv",
  r_version = R.version.string,
  r_package = paste0("rugarch ", as.character(packageVersion("rugarch"))),
  r_function = "rugarch::ugarchfit",
  r_script = "tests/benchmarks/garch.R",
  params = list(
    time = "date",
    value = "value",
    p = 1L,
    q = 1L,
    mean = "Constant",
    dist = "normal"
  ),
  expected = list(
    coefficients = list(
      mu = unname(cf["mu"]),
      omega = unname(cf["omega"]),
      "alpha[1]" = unname(cf["alpha1"]),
      "beta[1]" = unname(cf["beta1"])
    ),
    standard_errors = list(
      mu = unname(se["mu"]),
      omega = unname(se["omega"]),
      "alpha[1]" = unname(se["alpha1"]),
      "beta[1]" = unname(se["beta1"])
    ),
    p_values = list(
      mu = unname(pvalues["mu"]),
      omega = unname(pvalues["omega"]),
      "alpha[1]" = unname(pvalues["alpha1"]),
      "beta[1]" = unname(pvalues["beta1"])
    ),
    log_likelihood = as.numeric(likelihood(fit)),
    aic = as.numeric(infocriteria(fit)[1]),
    bic = as.numeric(infocriteria(fit)[2]),
    aic_total = as.numeric(-2 * likelihood(fit) + 2 * length(cf)),
    bic_total = as.numeric(-2 * likelihood(fit) + length(cf) * log(length(y))),
    persistence = as.numeric(persistence(fit)),
    convergence = as.integer(fit@fit$convergence)
  ),
  rtol = 1e-3,
  tolerance_rationale = paste(
    "Tolérance de la spécification T22.11 pour ARIMA/GARCH/VAR : rel=1e-3",
    "sur les paramètres, justifiée par des optimiseurs et conventions",
    "d'initialisation de la variance différents (arch 9.0.0 : SLSQP,",
    "backcast variance inconditionnelle sur l'échantillon complet,",
    "aligné sur rugarch rec.init='all' ; rugarch : solveur hybride).",
    "Les paramètres, la log-vraisemblance, l'AIC, le BIC et la",
    "persistance concordent à mieux que 1e-3. Les erreurs standard et",
    "p-values ne sont pas comparées numériquement en raison des méthodes",
    "de covariance (robuste/sandwich côté arch par défaut, standard côté",
    "rugarch) et sont conservées à titre documentaire."
  )
)

writeLines(
  toJSON(result, auto_unbox = TRUE, digits = NA, pretty = TRUE, null = "null"),
  out_path
)
