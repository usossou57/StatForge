#!/usr/bin/env Rscript
# Référence R pour T21.2 — modèle de Cox (survival::coxph, ties = "efron").
# Rejouer depuis la racine du dépôt :
#   Rscript tests/benchmarks/cox_ph.R [fichier_json_de_sortie]

suppressPackageStartupMessages(library(survival))
suppressPackageStartupMessages(library(jsonlite))

args <- commandArgs(trailingOnly = TRUE)
out_path <- if (length(args) >= 1) args[[1]] else "tests/benchmarks/cox_ph.json"

df <- read.csv("tests/benchmarks/data/survival_demo.csv")
fit <- coxph(Surv(time, event) ~ x1 + x2, data = df, ties = "efron")
s <- summary(fit)

as_named_list <- function(x) {
  as.list(setNames(as.numeric(x), names(x)))
}

result <- list(
  method_id = "cox_ph",
  dataset = "tests/benchmarks/data/survival_demo.csv",
  r_version = R.version.string,
  r_function = "survival::coxph",
  r_script = "tests/benchmarks/cox_ph.R",
  params = list(
    duration = "time",
    event = "event",
    predictors = c("x1", "x2"),
    ties = "efron"
  ),
  expected = list(
    coef = as_named_list(coef(fit)),
    hr = as_named_list(exp(coef(fit))),
    se = as_named_list(s$coefficients[, "se(coef)"]),
    ci_lower = as_named_list(s$conf.int[, "lower .95"]),
    ci_upper = as_named_list(s$conf.int[, "upper .95"]),
    p_value = as_named_list(s$coefficients[, "Pr(>|z|)"]),
    concordance = as.numeric(concordance(fit)$concordance),
    log_likelihood = as.numeric(logLik(fit)),
    aic = as.numeric(AIC(fit))
  ),
  rtol = 1e-4,
  tolerance_rationale = paste(
    "Vraisemblance partielle maximisée par optimisation itérative ; les deux",
    "implémentations utilisent les exemples de risque d'Efron : rel=1e-4",
    "(V2 §6.3, Cox)."
  )
)

writeLines(
  toJSON(result, auto_unbox = TRUE, digits = NA, pretty = TRUE),
  out_path
)
