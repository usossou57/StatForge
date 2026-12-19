#!/usr/bin/env Rscript
# Référence R pour T21.1 — test de log-rank (survival::survdiff, rho = 0).
# Rejouer depuis la racine du dépôt :
#   Rscript tests/benchmarks/logrank_test.R [fichier_json_de_sortie]

suppressPackageStartupMessages(library(survival))
suppressPackageStartupMessages(library(jsonlite))

args <- commandArgs(trailingOnly = TRUE)
out_path <- if (length(args) >= 1) args[[1]] else "tests/benchmarks/logrank_test.json"

df <- read.csv("tests/benchmarks/data/survival_demo.csv")
fit <- survdiff(Surv(time, event) ~ group, data = df, rho = 0)
chisq <- as.numeric(fit$chisq)
df_chisq <- as.integer(length(fit$n) - 1)
p_value <- pchisq(chisq, df = df_chisq, lower.tail = FALSE)

result <- list(
  method_id = "logrank_test",
  dataset = "tests/benchmarks/data/survival_demo.csv",
  r_version = R.version.string,
  r_function = "survival::survdiff",
  r_script = "tests/benchmarks/logrank_test.R",
  params = list(duration = "time", event = "event", group = "group"),
  expected = list(
    test_statistic = chisq,
    p_value = as.numeric(p_value),
    df = df_chisq
  ),
  rtol = 1e-6,
  tolerance_rationale = paste(
    "Statistique du score log-rank et variance hypergéométrique calculées de",
    "façon exacte (rho=0, sans pondération) : rel=1e-6 (V2 §6.3)."
  )
)

writeLines(
  toJSON(result, auto_unbox = TRUE, digits = NA, pretty = TRUE),
  out_path
)
