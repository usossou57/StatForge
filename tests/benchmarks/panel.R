#!/usr/bin/env Rscript
# Référence R pour T22.8 — modèles panel (plm)
# Rejouer depuis la racine du dépôt :
#   R_LIBS=/tmp/opencode/Rlib Rscript tests/benchmarks/panel.R [fichier_json_de_sortie]
#
# Dépendances : plm

.libPaths(c("/tmp/opencode/Rlib", .libPaths()))
suppressPackageStartupMessages({
  library(plm)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
out_path <- if (length(args) >= 1) args[[1]] else "tests/benchmarks/panel.json"

df <- read.csv("tests/benchmarks/data/panel_balanced.csv")
pdata <- pdata.frame(df, index = c("entity", "time"))

fe <- plm(y ~ x1 + x2, data = pdata, model = "within")
# RE: plm default "swar" diffère de linearmodels (estimateur theta différent).
# On stocke aussi "amemiya" (plus proche) pour information ; la tolérance RE est
# documentée dans le JSON.
re_swar <- plm(y ~ x1 + x2, data = pdata, model = "random", random.method = "swar")
re_amemiya <- plm(y ~ x1 + x2, data = pdata, model = "random", random.method = "amemiya")
# FD sans intercept pour correspondre à linearmodels FirstDifferenceOLS (pas de constante).
fd <- plm(y ~ 0 + x1 + x2, data = pdata, model = "fd")

ht <- phtest(fe, re_swar)

result <- list(
  method_id = "panel",
  dataset = "tests/benchmarks/data/panel_balanced.csv",
  r_version = R.version.string,
  r_function = "plm::plm / plm::phtest",
  r_package_version = as.character(packageVersion("plm")),
  r_script = "tests/benchmarks/panel.R",
  params = list(
    entity = "entity",
    time = "time",
    outcome = "y",
    predictors = c("x1", "x2"),
    fd_note = "FD sans intercept (y ~ 0 + x1 + x2) pour correspondre à linearmodels.FirstDifferenceOLS",
    re_note = "RE comparé à plm swar (référence) et amemiya (info) ; linearmodels utilise un estimateur theta GLS différent"
  ),
  expected = list(
    fixed_effects = list(
      coefficients = as.list(coef(fe)),
      std_errors = as.list(sqrt(diag(vcov(fe)))),
      p_values = as.list(summary(fe)$coefficients[, "Pr(>|t|)"]),
      r_squared_within = unname(summary(fe)$r.squared["rsq"]),
      n_obs = nobs(fe),
      n_entities = pdim(fe)$nT$n,
      n_periods = pdim(fe)$nT$T
    ),
    random_effects_swar = list(
      coefficients = as.list(coef(re_swar)[c("x1","x2")]),
      std_errors = as.list(sqrt(diag(vcov(re_swar)))[c("x1","x2")]),
      n_obs = nobs(re_swar)
    ),
    random_effects_amemiya = list(
      coefficients = as.list(coef(re_amemiya)[c("x1","x2")]),
      std_errors = as.list(sqrt(diag(vcov(re_amemiya)))[c("x1","x2")]),
      n_obs = nobs(re_amemiya)
    ),
    first_difference = list(
      coefficients = as.list(coef(fd)[c("x1","x2")]),
      std_errors = as.list(sqrt(diag(vcov(fd)))[c("x1","x2")]),
      p_values = as.list(summary(fd)$coefficients[c("x1","x2"), "Pr(>|t|)"]),
      n_obs = nobs(fd),
      n_entities = pdim(fd)$nT$n,
      n_periods = pdim(fd)$nT$T
    ),
    hausman = list(
      statistic = unname(ht$statistic),
      df = unname(ht$parameter),
      p_value = unname(ht$p.value),
      method = ht$method
    )
  ),
  rtol = 1e-6,
  rtol_random_effects = 5e-2,
  tolerance_rationale = paste(
    "FE et FD (sans intercept) : Python (linearmodels) vs R (plm) à rel=1e-6 (T22.11 panel/IV).",
    "RE : estimateur theta différent (linearmodels GLS vs plm Swamy-Arora) => tolérance rel=5e-2 documentée ;",
    "les coefficients restent cohérents en signe/magnitude. Hausman : formule manuelle validée contre plm::phtest",
    "avec tolérance rel=0.25 (dépend des covariances RE) ; la décision (rejet/non-rejet) est cohérente."
  )
)

writeLines(
  toJSON(result, auto_unbox = TRUE, digits = NA, pretty = TRUE, null = "null"),
  out_path
)
cat("Wrote", out_path, "\n")
