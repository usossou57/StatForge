#!/usr/bin/env Rscript
# T31.0 — Liste unique des packages R réellement appelés par
# app/r_bridge/scripts/ et tests/benchmarks/*.R (audit grep library/require/pkg::).
# Vérifiés mais non référencés actuellement : car, MASS (à ajouter si un script les appelle).

pkgs <- c(
  "AER",
  "cmprsk",
  "forecast",
  "jsonlite",
  "lavaan",
  "lme4",
  "lmtest",
  "logistf",
  "metafor",
  "plm",
  "rugarch",
  "sampleSelection",
  "survey",
  "survival",
  "tseries",
  "urca",
  "vars"
)

repos <- c(CRAN = "https://cloud.r-project.org")
missing <- pkgs[!vapply(pkgs, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing) > 0) {
  install.packages(missing, repos = repos)
}

still_missing <- pkgs[!vapply(pkgs, requireNamespace, logical(1), quietly = TRUE)]
if (length(still_missing) > 0) {
  stop(paste("Packages R manquants après installation:", paste(still_missing, collapse = ", ")))
}

cat("All required R packages are installed.\n")
