#!/usr/bin/env Rscript
# Référence R pour T21.1 — Kaplan-Meier (survival::survfit).
# Rejouer depuis la racine du dépôt :
#   Rscript tests/benchmarks/kaplan_meier.R [fichier_json_de_sortie]
# Les valeurs sont stockées dans tests/benchmarks/kaplan_meier.json et ne sont
# jamais recalculées lors de l'exécution des tests (V2 §6.3).

suppressPackageStartupMessages(library(survival))
suppressPackageStartupMessages(library(jsonlite))

args <- commandArgs(trailingOnly = TRUE)
out_path <- if (length(args) >= 1) args[[1]] else "tests/benchmarks/kaplan_meier.json"

df <- read.csv("tests/benchmarks/data/survival_demo.csv")
fit <- survfit(Surv(time, event) ~ 1, data = df)
s <- summary(fit)

# Convention de médiane identique à lifelines : premier temps où S(t) <= 0,5.
# (quantile.survfit renvoie un point milieu lorsque S(t) = 0,5 exactement.)
median_survival <- min(s$time[s$surv <= 0.5 + 1e-9])

result <- list(
  method_id = "kaplan_meier",
  dataset = "tests/benchmarks/data/survival_demo.csv",
  r_version = R.version.string,
  r_function = "survival::survfit",
  r_script = "tests/benchmarks/kaplan_meier.R",
  params = list(duration = "time", event = "event"),
  expected = list(
    times = as.numeric(s$time),
    survival = as.numeric(s$surv),
    median_survival = as.numeric(median_survival)
  ),
  rtol = 1e-6,
  tolerance_rationale = paste(
    "Estimateur produit-limite exact sur les temps d'événement communs :",
    "même algorithme, rel=1e-6 (V2 §6.3). La médiane suit la même convention",
    "(premier temps où S(t) <= 0,5 à 1e-9 près) car quantile.survfit renvoie un point",
    "milieu lorsque S(t)=0,5. Les IC de survie ne sont pas comparés :",
    "lifelines utilise Greenwood exponentiel tandis que survfit utilise",
    "conf.type='log' par défaut."
  )
)

writeLines(
  toJSON(result, auto_unbox = TRUE, digits = NA, pretty = TRUE),
  out_path
)
