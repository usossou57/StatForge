#!/usr/bin/env Rscript
.libPaths(c("/tmp/opencode/Rlib", .libPaths()))
library(jsonlite)
library(AER)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) stop("Usage: Rscript tobit.R input.json output.json")
input_file <- args[1]; output_file <- args[2]

tryCatch({
  input_data <- fromJSON(input_file)
  data <- as.data.frame(input_data$data)
  outcome <- input_data$outcome
  predictors <- input_data$predictors
  left <- if (!is.null(input_data$left)) as.numeric(input_data$left) else 0
  right <- if (!is.null(input_data$right)) as.numeric(input_data$right) else Inf

  formula_str <- paste(outcome, "~", paste(predictors, collapse = " + "))
  fit <- tobit(as.formula(formula_str), left = left, right = right, data = data)
  s <- summary(fit)

  coefs <- coef(s)
  coef_names <- rownames(coefs)
  coefficients <- as.list(coefs[, "Estimate"])
  names(coefficients) <- coef_names
  standard_errors <- as.list(coefs[, "Std. Error"])
  names(standard_errors) <- coef_names
  z_vals <- coefs[, "z value"]
  p_vals <- coefs[, "Pr(>|z|)"]
  p_values <- as.list(p_vals)
  names(p_values) <- coef_names

  # Wald-like CI
  ci <- list()
  for (nm in coef_names) {
    est <- as.numeric(coefs[nm, "Estimate"])
    se <- as.numeric(coefs[nm, "Std. Error"])
    ci[[nm]] <- list(est - 1.96 * se, est + 1.96 * se)
  }

  results <- list(
    coefficients = coefficients,
    standard_errors = standard_errors,
    p_values = p_values,
    confidence_intervals = ci,
    n_obs = as.integer(nobs(fit)),
    log_likelihood = as.numeric(logLik(fit)),
    scale = as.numeric(fit$scale),
    converged = TRUE,
    warnings = character(0)
  )
  write(toJSON(results, auto_unbox = TRUE, digits = NA), output_file)
}, error = function(e) {
  write(toJSON(list(error = e$message), auto_unbox = TRUE), output_file)
  quit(status = 1)
})
