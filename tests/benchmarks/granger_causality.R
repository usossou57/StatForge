#!/usr/bin/env Rscript
# Référence R pour T22.2 — Causalité de Granger (lmtest::grangertest).
# Rejouer depuis la racine du dépôt :
#   Rscript tests/benchmarks/granger_causality.R [fichier_json_de_sortie]
# Les valeurs sont stockées dans tests/benchmarks/granger_causality.json et
# ne sont jamais recalculées lors de l'exécution des tests (V2 §6.3).

suppressPackageStartupMessages(library(jsonlite))
suppressPackageStartupMessages(library(lmtest))

args <- commandArgs(trailingOnly = TRUE)
out_path <- if (length(args) >= 1) {
  args[[1]]
} else {
  "tests/benchmarks/granger_causality.json"
}

df <- read.csv("tests/benchmarks/data/timeseries_multivariate.csv")

# H0 de grangertest(effect ~ cause) : cause ne Granger-cause pas effect.
g1 <- lmtest::grangertest(effect ~ cause, order = 1, data = df)
g2 <- lmtest::grangertest(effect ~ cause, order = 2, data = df)

result <- list(
  method_id = "granger_causality",
  dataset = "tests/benchmarks/data/timeseries_multivariate.csv",
  r_version = R.version.string,
  r_function = "lmtest::grangertest",
  r_script = "tests/benchmarks/granger_causality.R",
  params = list(
    time = "date",
    cause = "cause",
    effect = "effect",
    max_lag = 2L
  ),
  expected = list(
    lag_1 = list(
      f_statistic = as.numeric(g1$F[2]),
      p_value = as.numeric(g1$`Pr(>F)`[2])
    ),
    lag_2 = list(
      f_statistic = as.numeric(g2$F[2]),
      p_value = as.numeric(g2$`Pr(>F)`[2])
    )
  ),
  rtol = 1e-6,
  tolerance_rationale = paste(
    "lmtest::grangertest et statsmodels grangercausalitytests",
    "(ssr_ftest) estiment le même modèle VAR avec constante et calculent le",
    "même test F d'exclusion des retards de la cause ; les statistiques F et",
    "les p-values concordent à la précision flottante près (rtol=1e-6)."
  )
)

writeLines(
  toJSON(result, auto_unbox = TRUE, digits = NA, pretty = TRUE),
  out_path
)
