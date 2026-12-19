#!/usr/bin/env Rscript
# Référence R pour T21.3 — modèles AFT paramétriques (survival::survreg).
# Rejouer depuis la racine du dépôt :
#   Rscript tests/benchmarks/aft_regression.R [fichier_json_de_sortie]

suppressPackageStartupMessages(library(survival))
suppressPackageStartupMessages(library(jsonlite))

args <- commandArgs(trailingOnly = TRUE)
out_path <- if (length(args) >= 1) args[[1]] else "tests/benchmarks/aft_regression.json"

df <- read.csv("tests/benchmarks/data/survival_demo.csv")

as_named_list <- function(x) {
  as.list(setNames(as.numeric(x), names(x)))
}

fit_distribution <- function(dist) {
  fit <- survreg(Surv(time, event) ~ x1 + x2, data = df, dist = dist)
  coefs <- coef(fit)
  names(coefs)[names(coefs) == "(Intercept)"] <- "Intercept"
  list(
    coef = as_named_list(coefs),
    log_scale = as.numeric(log(fit$scale)),
    log_likelihood = as.numeric(logLik(fit)),
    aic = as.numeric(AIC(fit))
  )
}

result <- list(
  method_id = "aft_regression",
  dataset = "tests/benchmarks/data/survival_demo.csv",
  r_version = R.version.string,
  r_function = "survival::survreg",
  r_script = "tests/benchmarks/aft_regression.R",
  params = list(
    duration = "time",
    event = "event",
    predictors = c("x1", "x2"),
    distributions = c("weibull", "lognormal", "loglogistic")
  ),
  expected = list(
    distributions = list(
      weibull = fit_distribution("weibull"),
      lognormal = fit_distribution("lognormal"),
      loglogistic = fit_distribution("loglogistic")
    )
  ),
  rtol = 1e-4,
  tolerance_rationale = paste(
    "Optimisation itérative de la vraisemblance (survreg) : rel=1e-4",
    "(V2 §6.3, AFT). Les coefficients de localisation sont exprimés sur",
    "l'échelle log du temps ; log_scale = log(sigma) où sigma est le",
    "paramètre d'échelle de survreg."
  )
)

writeLines(
  toJSON(result, auto_unbox = TRUE, digits = NA, pretty = TRUE),
  out_path
)
