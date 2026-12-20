#!/usr/bin/env Rscript
# Référence R pour T22.9 — IV 2SLS (AER::ivreg)
# Rejouer depuis la racine du dépôt :
#   Rscript tests/benchmarks/iv_2sls.R [fichier_json_de_sortie]
#
# Dépendances : AER, jsonlite

suppressPackageStartupMessages({
  library(AER)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
out_path <- if (length(args) >= 1) args[[1]] else "tests/benchmarks/iv_2sls.json"

df <- read.csv("tests/benchmarks/data/iv_data.csv")
# 2SLS: y ~ ex1 + x_endog | ex1 + z1 + z2
fit <- ivreg(y ~ x_endog + ex1 | ex1 + z1 + z2, data = df)
s <- summary(fit, diagnostics = TRUE)

# first stage F for x_endog
fs <- lm(x_endog ~ ex1 + z1 + z2, data = df)
fs_restricted <- lm(x_endog ~ ex1, data = df)
fs_f <- anova(fs_restricted, fs)$F[2]
fs_p <- anova(fs_restricted, fs)$`Pr(>F)`[2]

diag <- s$diagnostics
# diagnostics rows: Weak instruments, Wu-Hausman, Sargan

result <- list(
  method_id = "iv_2sls",
  dataset = "tests/benchmarks/data/iv_data.csv",
  r_version = R.version.string,
  r_function = "AER::ivreg",
  r_package_version = as.character(packageVersion("AER")),
  r_script = "tests/benchmarks/iv_2sls.R",
  params = list(
    outcome = "y",
    endogenous = c("x_endog"),
    instruments = c("z1", "z2"),
    exogenous = c("ex1"),
    add_constant = TRUE
  ),
  expected = list(
    coefficients = as.list(coef(fit)),
    std_errors = as.list(coef(s)[, "Std. Error"]),
    p_values = as.list(coef(s)[, "Pr(>|t|)"]),
    n_obs = nobs(fit),
    weak_instruments_f = unname(diag["Weak instruments", "statistic"]),
    weak_instruments_p = unname(diag["Weak instruments", "p-value"]),
    wu_hausman_stat = unname(diag["Wu-Hausman", "statistic"]),
    wu_hausman_p = unname(diag["Wu-Hausman", "p-value"]),
    sargan_stat = unname(diag["Sargan", "statistic"]),
    sargan_p = unname(diag["Sargan", "p-value"]),
    first_stage_f_manual = fs_f
  ),
  rtol = 1e-6,
  tolerance_rationale = paste(
    "2SLS Python (linearmodels) vs R (AER::ivreg). Tolérance rel=1e-6 pour panel/IV (T22.11).",
    "Les coefficients, SE, Wu-Hausman et Sargan doivent concorder."
  )
)

writeLines(toJSON(result, auto_unbox = TRUE, digits = NA, pretty = TRUE, null = "null"), out_path)
cat("Wrote", out_path, "\n")
