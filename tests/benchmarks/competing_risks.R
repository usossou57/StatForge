#!/usr/bin/env Rscript
# Référence R pour T21.4 — risques concurrents (cmprsk::cuminc, Aalen-Johansen).
# Rejouer depuis la racine du dépôt :
#   Rscript tests/benchmarks/competing_risks.R [fichier_json_de_sortie]

suppressPackageStartupMessages(library(cmprsk))
suppressPackageStartupMessages(library(jsonlite))

args <- commandArgs(trailingOnly = TRUE)
out_path <- if (length(args) >= 1) args[[1]] else "tests/benchmarks/competing_risks.json"

df <- read.csv("tests/benchmarks/data/survival_demo.csv")
fit <- cuminc(df$cr_time, df$event_type, cencode = 0)
grid_times <- c(0, 5, 10, 20, 40, 60, 80, 100)
tp <- timepoints(fit, times = grid_times)
cuminc_cause1 <- as.numeric(tp$est["1 1", ])

result <- list(
  method_id = "competing_risks",
  dataset = "tests/benchmarks/data/survival_demo.csv",
  r_version = R.version.string,
  r_function = "cmprsk::cuminc",
  r_script = "tests/benchmarks/competing_risks.R",
  params = list(
    duration = "cr_time",
    event_type = "event_type",
    event_of_interest = 1,
    cencode = 0
  ),
  expected = list(
    times = grid_times,
    cumulative_incidence = cuminc_cause1
  ),
  rtol = 1e-4,
  tolerance_rationale = paste(
    "Estimateur d'Aalen-Johansen pour l'incidence cumulative du risque 1 ;",
    "cuminc et lifelines gèrent les risques concurrents sur les mêmes temps",
    "d'événement. Tolérance rel=1e-4 justifiée par l'optimisation numérique",
    "et l'accumulation en virgule flottante (aucune tolérance spécifique",
    "T21 pour cmprsk ; alignée sur les autres méthodes itératives)."
  )
)

writeLines(
  toJSON(result, auto_unbox = TRUE, digits = NA, pretty = TRUE),
  out_path
)
