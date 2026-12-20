#!/usr/bin/env Rscript
# Référence déterministe pour T22.7 — métriques de backtesting.
# Les métriques sont des formules (MAE/RMSE/MAPE/MASE) ; la référence est
# calculée en R sur des vecteurs fixes pour validation croisée.
# Rejouer depuis la racine du dépôt :
#   Rscript tests/benchmarks/backtest_metrics.R [fichier_json_de_sortie]

suppressPackageStartupMessages(library(jsonlite))

args <- commandArgs(trailingOnly = TRUE)
out_path <- if (length(args) >= 1) args[[1]] else "tests/benchmarks/backtest_metrics.json"

actual <- c(10.0, 10.5, 11.0, 9.5, 10.2)
predicted <- c(9.8, 10.7, 10.9, 9.8, 10.0)
train <- c(8.0, 8.5, 9.0, 9.2, 9.5, 9.8, 10.0, 10.1, 10.0, 10.2)

mae <- mean(abs(actual - predicted))
rmse <- sqrt(mean((actual - predicted)^2))
mape <- mean(abs((actual - predicted) / actual)) * 100
scale <- mean(abs(diff(train, lag = 1)))
mase <- mean(abs(actual - predicted)) / scale

# Cas garde-fou MAPE (zéro réel)
actual_zero <- c(0.0, 1.0, 2.0)
pred_zero <- c(0.1, 0.9, 2.1)
mape_zero <- NULL

result <- list(
  method_id = "backtest_series",
  dataset = "tests/benchmarks/data/forecast_metrics_vectors.json",
  r_version = R.version.string,
  r_function = "base::mean/sqrt/diff",
  r_script = "tests/benchmarks/backtest_metrics.R",
  params = list(
    actual = actual,
    predicted = predicted,
    train = train,
    seasonality = 1
  ),
  expected = list(
    mae = mae,
    rmse = rmse,
    mape = mape,
    mase = mase,
    mape_with_zero_actual = mape_zero
  ),
  rtol = 1e-12,
  tolerance_rationale = paste(
    "Métriques déterministes (formules exactes). Validation croisée R/Python",
    "sur vecteurs fixes. MAPE doit être indéfinie (null) quand une valeur",
    "réelle est nulle (garde-fou spec T22.7)."
  )
)

writeLines(
  toJSON(result, auto_unbox = TRUE, digits = NA, pretty = TRUE, null = "null"),
  out_path
)
