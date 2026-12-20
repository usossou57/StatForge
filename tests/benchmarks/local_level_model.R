#!/usr/bin/env Rscript
# Référence R pour T22.6 — Modèle de niveau local (stats::StructTS, type="level").
# Rejouer depuis la racine du dépôt :
#   Rscript tests/benchmarks/local_level_model.R [fichier_json_de_sortie]
# Les valeurs sont stockées dans tests/benchmarks/local_level_model.json et ne sont
# jamais recalculées lors de l'exécution des tests (V2 §6.3).

suppressPackageStartupMessages(library(jsonlite))

args <- commandArgs(trailingOnly = TRUE)
out_path <- if (length(args) >= 1) args[[1]] else "tests/benchmarks/local_level_model.json"

df <- read.csv("tests/benchmarks/data/timeseries_statespace.csv")
y <- ts(df$value, frequency = 12)

fit <- StructTS(y, type = "level")

result <- list(
  method_id = "local_level_model",
  dataset = "tests/benchmarks/data/timeseries_statespace.csv",
  r_version = R.version.string,
  r_function = "stats::StructTS",
  r_script = "tests/benchmarks/local_level_model.R",
  params = list(
    time = "date",
    value = "value"
  ),
  expected = list(
    coefficients = list(
      "sigma2.level" = unname(fit$coef["level"]),
      "sigma2.irregular" = unname(fit$coef["epsilon"])
    ),
    loglik_r_structts = as.numeric(fit$loglik)
  ),
  rtol = 1e-3,
  tolerance_rationale = paste(
    "stats::StructTS (type='level') est la référence R de base pour le",
    "modèle de niveau local. Les variances estimées (level/epsilon) sont",
    "comparées à rel=1e-3. La log-vraisemblance n'est pas comparée",
    "numériquement : StructTS et statsmodels utilisent des conventions",
    "d'initialisation/diffuse likelihood différentes (loglik R conservée",
    "à titre documentaire)."
  )
)

writeLines(
  toJSON(result, auto_unbox = TRUE, digits = NA, pretty = TRUE, null = "null"),
  out_path
)
