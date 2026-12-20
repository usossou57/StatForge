#!/usr/bin/env Rscript
# Référence R pour T22.1 — Lissage exponentiel de Holt-Winters.
# Rejouer depuis la racine du dépôt :
#   Rscript tests/benchmarks/holt_winters.R [fichier_json_de_sortie]
# Les valeurs sont stockées dans tests/benchmarks/holt_winters.json et ne sont
# jamais recalculées lors de l'exécution des tests (V2 §6.3).

suppressPackageStartupMessages(library(forecast))
suppressPackageStartupMessages(library(jsonlite))

args <- commandArgs(trailingOnly = TRUE)
out_path <- if (length(args) >= 1) args[[1]] else "tests/benchmarks/holt_winters.json"

df <- read.csv("tests/benchmarks/data/timeseries_demo.csv")
period <- 12L
y <- ts(df$value, frequency = period)

# Référence principale : forecast::hw("AAA"), formulation espace d'état de
# Holt-Winters additive, directement comparable à statsmodels.
fit <- forecast::hw(y, seasonal = "additive", h = 1)

# Alternative historique demandée par la spécification (stats::HoltWinters).
# Ses états initiaux et son optimiseur diffèrent de statsmodels ; ses sorties
# sont conservées pour documentation, pas pour l'assertion principale.
fit_stats <- stats::HoltWinters(y, seasonal = "add")

result <- list(
  method_id = "holt_winters",
  dataset = "tests/benchmarks/data/timeseries_demo.csv",
  r_version = R.version.string,
  r_function = "forecast::hw",
  r_alternative_function = "stats::HoltWinters",
  r_script = "tests/benchmarks/holt_winters.R",
  params = list(
    time = "date",
    value = "value",
    seasonal_periods = period,
    trend = "add",
    seasonal = "add"
  ),
  expected = list(
    fitted = as.numeric(fit$fitted),
    alpha = as.numeric(fit$model$par["alpha"]),
    beta = as.numeric(fit$model$par["beta"]),
    gamma = as.numeric(fit$model$par["gamma"]),
    sse = sum(fit$residuals^2, na.rm = TRUE)
  ),
  alternative_stats_holt_winters = list(
    alpha = as.numeric(fit_stats$alpha),
    beta = as.numeric(fit_stats$beta),
    gamma = as.numeric(fit_stats$gamma),
    sse = as.numeric(fit_stats$SSE),
    fitted = as.numeric(fit_stats$fitted[, "xhat"])
  ),
  rtol = 5e-3,
  tolerance_rationale = paste(
    "statsmodels.ExponentialSmoothing et forecast::hw estiment tous deux un",
    "modèle espace d'état Holt-Winters additif, mais leurs optimiseurs et",
    "initialisations diffèrent (L-BFGS-B avec états initiaux estimés côté",
    "statsmodels, initialisation heuristique/optimisation côté R). L'écart",
    "relatif maximal observé sur les valeurs ajustées communes est d'environ",
    "3e-3, d'où rtol=5e-3. stats::HoltWinters utilise une paramétrisation et",
    "un objectif différents (états initiaux par décomposition, SSE à partir de",
    "la deuxième saison) : ses valeurs sont fournies à titre documentaire et",
    "ne sont pas comparées avec une tolérance stricte."
  )
)

writeLines(
  toJSON(result, auto_unbox = TRUE, digits = NA, pretty = TRUE),
  out_path
)
