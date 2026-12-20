#!/usr/bin/env Rscript
# Référence R pour T22.2 — Test de stationnarité KPSS (tseries::kpss.test).
# Rejouer depuis la racine du dépôt :
#   Rscript tests/benchmarks/kpss_test.R [fichier_json_de_sortie]
# Les valeurs sont stockées dans tests/benchmarks/kpss_test.json et ne sont
# jamais recalculées lors de l'exécution des tests (V2 §6.3).

suppressPackageStartupMessages(library(jsonlite))
suppressPackageStartupMessages(library(tseries))

args <- commandArgs(trailingOnly = TRUE)
out_path <- if (length(args) >= 1) args[[1]] else "tests/benchmarks/kpss_test.json"

df <- read.csv("tests/benchmarks/data/timeseries_multivariate.csv")
x <- df$rw
n <- length(x)
# lshort = TRUE : l = trunc(4 * (n / 100)^0.25) = 4, identique à
# statsmodels kpss(regression="c", nlags=4).
l <- trunc(4 * (n / 100)^0.25)

fit <- suppressWarnings(tseries::kpss.test(x, null = "Level", lshort = TRUE))

result <- list(
  method_id = "kpss_test",
  dataset = "tests/benchmarks/data/timeseries_multivariate.csv",
  r_version = R.version.string,
  r_function = "tseries::kpss.test",
  r_script = "tests/benchmarks/kpss_test.R",
  params = list(
    time = "date",
    value = "rw",
    regression = "c",
    nlags = l
  ),
  expected = list(
    statistic = as.numeric(fit$statistic),
    lag_order = as.numeric(fit$parameter),
    p_value = as.numeric(fit$p.value),
    decision_r_5pct = "reject_stationarity"
  ),
  rtol = 1e-6,
  tolerance_rationale = paste(
    "tseries::kpss.test(null='Level', lshort=TRUE) et",
    "statsmodels kpss(regression='c', nlags=4) calculent la même",
    "statistique KPSS avec la même correction de Newey-West",
    "(lissage de Bartlett, l = trunc(4*(n/100)^0.25) = 4) : statistique,",
    "nombre de décalages et p-value concordent à la précision flottante près",
    "(rtol=1e-6). Pour la série 'rw', la p-value est bornée à 0,01 dans les",
    "deux implémentations (hors table) ; ce bornage est signalé dans les",
    "warnings de statsmodels."
  )
)

writeLines(
  toJSON(result, auto_unbox = TRUE, digits = NA, pretty = TRUE),
  out_path
)
