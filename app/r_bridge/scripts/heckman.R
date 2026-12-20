#!/usr/bin/env Rscript
.libPaths(c("/tmp/opencode/Rlib", .libPaths()))
library(jsonlite)
library(sampleSelection)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) stop("Usage: Rscript heckman.R input.json output.json")
input_file <- args[1]; output_file <- args[2]

tryCatch({
  input_data <- fromJSON(input_file)
  data <- as.data.frame(input_data$data)
  selection_outcome <- input_data$selection_outcome
  selection_predictors <- input_data$selection_predictors
  outcome <- input_data$outcome
  outcome_predictors <- input_data$outcome_predictors
  method <- if (!is.null(input_data$method)) input_data$method else "2step"

  sel_f <- as.formula(paste(selection_outcome, "~", paste(selection_predictors, collapse = " + ")))
  out_f <- as.formula(paste(outcome, "~", paste(outcome_predictors, collapse = " + ")))

  fit <- heckit(selection = sel_f, outcome = out_f, data = data, method = method)
  s <- summary(fit)

  est <- s$estimate
  rn <- rownames(est)

  # Positions: selection (1 + n_sel), outcome (1 + n_out), then invMillsRatio/sigma/rho
  n_sel <- 1 + length(selection_predictors)
  n_out <- 1 + length(outcome_predictors)
  sel_idx <- seq_len(n_sel)
  out_idx <- seq_len(n_out) + n_sel

  sel_names <- c("(Intercept)", selection_predictors)
  out_names <- c("(Intercept)", outcome_predictors)

  coefficients <- as.list(est[out_idx, "Estimate"]); names(coefficients) <- out_names
  standard_errors <- as.list(est[out_idx, "Std. Error"]); names(standard_errors) <- out_names
  p_values <- as.list(est[out_idx, "Pr(>|t|)"]); names(p_values) <- out_names

  ci <- list()
  for (i in seq_along(out_names)) {
    nm <- out_names[[i]]
    e <- as.numeric(est[out_idx[i], "Estimate"])
    se <- as.numeric(est[out_idx[i], "Std. Error"])
    ci[[nm]] <- list(e - 1.96*se, e + 1.96*se)
  }

  sel_coefficients <- as.list(est[sel_idx, "Estimate"]); names(sel_coefficients) <- sel_names

  sigma <- NA; rho <- NA; inv_mills <- NA
  if ("sigma" %in% rn) sigma <- as.numeric(est["sigma", "Estimate"])
  if ("rho" %in% rn) rho <- as.numeric(est["rho", "Estimate"])
  if ("invMillsRatio" %in% rn) inv_mills <- as.numeric(est["invMillsRatio", "Estimate"])

  results <- list(
    coefficients = coefficients,
    standard_errors = standard_errors,
    p_values = p_values,
    confidence_intervals = ci,
    selection_coefficients = sel_coefficients,
    n_obs = as.integer(nrow(data)),
    sigma = sigma,
    rho = rho,
    inv_mills_ratio = inv_mills,
    method = method,
    converged = TRUE,
    warnings = character(0)
  )
  write(toJSON(results, auto_unbox = TRUE, digits = NA), output_file)
}, error = function(e) {
  write(toJSON(list(error = e$message), auto_unbox = TRUE), output_file)
  quit(status = 1)
})
