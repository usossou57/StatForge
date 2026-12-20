#!/usr/bin/env Rscript
# Référence R pour T22.1 — Décomposition STL (stats::stl).
# Rejouer depuis la racine du dépôt :
#   Rscript tests/benchmarks/stl_decomposition.R [fichier_json_de_sortie]
# Les valeurs sont stockées dans tests/benchmarks/stl_decomposition.json et ne
# sont jamais recalculées lors de l'exécution des tests (V2 §6.3).

suppressPackageStartupMessages(library(jsonlite))

args <- commandArgs(trailingOnly = TRUE)
out_path <- if (length(args) >= 1) args[[1]] else "tests/benchmarks/stl_decomposition.json"

df <- read.csv("tests/benchmarks/data/timeseries_demo.csv")
period <- 12L
y <- ts(df$value, frequency = period)

# Fenêtre saisonnière par défaut de statsmodels alignée sur celle utilisée ici :
# s.window = 7 + 4 * period. Les autres fenêtres et degrés restent ceux de
# stats::stl (t.window calculé par R, l.window = nextodd(period), degrés 0/1/1).
fit <- stats::stl(y, s.window = 7 + 4 * period)

result <- list(
  method_id = "stl_decomposition",
  dataset = "tests/benchmarks/data/timeseries_demo.csv",
  r_version = R.version.string,
  r_function = "stats::stl",
  r_script = "tests/benchmarks/stl_decomposition.R",
  params = list(time = "date", value = "value", period = period),
  expected = list(
    trend = as.numeric(fit$time.series[, "trend"]),
    seasonal = as.numeric(fit$time.series[, "seasonal"]),
    residual = as.numeric(fit$time.series[, "remainder"])
  ),
  rtol = 1e-6,
  tolerance_rationale = paste(
    "statsmodels.tsa.seasonal.STL et stats::stl implémentent le même algorithme",
    "Fortran NETLIB de Cleveland et al. (1990). En alignant les fenêtres et",
    "degrés LOESS sur les valeurs de stats::stl et en fixant inner_iter=2,",
    "outer_iter=0 (défauts de stats::stl sans robustesse), les composantes",
    "concordent à la précision flottante près ; tolérance relative 1e-6."
  )
)

writeLines(
  toJSON(result, auto_unbox = TRUE, digits = NA, pretty = TRUE),
  out_path
)
