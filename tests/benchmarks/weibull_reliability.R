#!/usr/bin/env Rscript
# Référence R pour T21.5 — fiabilité Weibull (survival::survreg, dist="weibull").
# Rejouer depuis la racine du dépôt :
#   Rscript tests/benchmarks/weibull_reliability.R [fichier_json_de_sortie]

suppressPackageStartupMessages(library(survival))
suppressPackageStartupMessages(library(jsonlite))

args <- commandArgs(trailingOnly = TRUE)
out_path <- if (length(args) >= 1) args[[1]] else "tests/benchmarks/weibull_reliability.json"

df <- read.csv("tests/benchmarks/data/survival_demo.csv")
fit <- survreg(Surv(time, event) ~ 1, data = df, dist = "weibull")

# Paramétrisation Weibull : S(t) = exp(-(t / lambda)^rho)
# survreg : log T = intercept + sigma * W ; lambda = exp(intercept), rho = 1/sigma
lambda <- exp(as.numeric(coef(fit)[1]))
rho <- 1 / as.numeric(fit$scale)
mttf <- lambda * gamma(1 + 1 / rho)
b10 <- lambda * (-log(0.9))^(1 / rho)
b50 <- lambda * (-log(0.5))^(1 / rho)
curve_times <- c(1, 10, 50, 100, 500)
reliability_curve <- as.numeric(
  pweibull(curve_times, shape = rho, scale = lambda, lower.tail = FALSE)
)

result <- list(
  method_id = "weibull_reliability",
  dataset = "tests/benchmarks/data/survival_demo.csv",
  r_version = R.version.string,
  r_function = "survival::survreg",
  r_script = "tests/benchmarks/weibull_reliability.R",
  params = list(duration = "time", event = "event"),
  expected = list(
    lambda = as.numeric(lambda),
    rho = as.numeric(rho),
    MTTF = as.numeric(mttf),
    B10 = as.numeric(b10),
    B50 = as.numeric(b50),
    reliability_times = curve_times,
    reliability_curve = reliability_curve
  ),
  rtol = 1e-4,
  tolerance_rationale = paste(
    "Estimation MLE itérative via survreg : rel=1e-4 (V2 §6.3).",
    "MTTF, B10 et B50 sont des transformations fermées des paramètres",
    "Weibull (gamma, quantiles) ; la courbe de fiabilité vaut",
    "S(t)=exp(-(t/lambda)^rho). t=1000 est omis (S ~ 1e-15, sensible à la",
    "précision de l'optimiseur)."
  )
)

writeLines(
  toJSON(result, auto_unbox = TRUE, digits = NA, pretty = TRUE),
  out_path
)
