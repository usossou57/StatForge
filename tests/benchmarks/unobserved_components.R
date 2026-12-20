#!/usr/bin/env Rscript
# Référence R pour T22.6 — Composantes non observées (cas niveau local),
# stats::StructTS(type="level"). Le cas niveau local valide la chaîne
# UnobservedComponents/statsmodels contre la référence R de base.
# Rejouer depuis la racine du dépôt :
#   Rscript tests/benchmarks/unobserved_components.R [fichier_json_de_sortie]

suppressPackageStartupMessages(library(jsonlite))

args <- commandArgs(trailingOnly = TRUE)
out_path <- if (length(args) >= 1) args[[1]] else "tests/benchmarks/unobserved_components.json"

df <- read.csv("tests/benchmarks/data/timeseries_statespace.csv")
y <- ts(df$value, frequency = 12)

fit <- StructTS(y, type = "level")

result <- list(
  method_id = "unobserved_components",
  dataset = "tests/benchmarks/data/timeseries_statespace.csv",
  r_version = R.version.string,
  r_function = "stats::StructTS",
  r_script = "tests/benchmarks/unobserved_components.R",
  params = list(
    time = "date",
    value = "value",
    level = "local level",
    trend = FALSE,
    seasonal = NULL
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
    "Le cas de référence est le modèle de niveau local (équivalent au cas",
    "StructTS type='level'), validé contre stats::StructTS. Les variances",
    "estimées sont comparées à rel=1e-3. La log-vraisemblance n'est pas",
    "comparée numériquement : conventions d'initialisation/diffuse likelihood",
    "différentes entre R et statsmodels (loglik R conservée à titre",
    "documentaire)."
  )
)

writeLines(
  toJSON(result, auto_unbox = TRUE, digits = NA, pretty = TRUE, null = "null"),
  out_path
)
