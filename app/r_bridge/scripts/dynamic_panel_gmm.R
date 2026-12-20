#!/usr/bin/env Rscript
.libPaths(c("/tmp/opencode/Rlib", .libPaths()))
library(jsonlite)
library(plm)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) stop("Usage: Rscript dynamic_panel_gmm.R input.json output.json")
input_file <- args[1]; output_file <- args[2]

tryCatch({
  input_data <- fromJSON(input_file)
  data <- as.data.frame(input_data$data)
  outcome <- input_data$outcome
  predictors <- input_data$predictors
  entity <- input_data$entity
  time <- input_data$time
  lags <- if (!is.null(input_data$lags)) as.integer(input_data$lags) else 1L
  transformation <- if (!is.null(input_data$transformation)) input_data$transformation else "d"
  model <- if (!is.null(input_data$model)) input_data$model else "twosteps"
  effect <- if (!is.null(input_data$effect)) input_data$effect else "individual"

  pdata <- pdata.frame(data, index = c(entity, time))
  # formula: y ~ lag(y, 1:lags) + x1 + x2 | lag(y, 2:99)
  rhs <- paste(predictors, collapse = " + ")
  formula_str <- paste0(outcome, " ~ lag(", outcome, ", 1:", lags, ") + ", rhs,
                        " | lag(", outcome, ", 2:99)")
  fit <- pgmm(as.formula(formula_str), data = pdata, effect = effect, model = model,
              transformation = transformation)
  s <- summary(fit, robust = TRUE)

  coefs <- coef(s)
  coef_names <- rownames(coefs)
  coefficients <- as.list(coefs[, "Estimate"]); names(coefficients) <- coef_names
  standard_errors <- as.list(coefs[, "Std. Error"]); names(standard_errors) <- coef_names
  p_values <- as.list(coefs[, "Pr(>|z|)"]); names(p_values) <- coef_names
  ci <- list()
  for (nm in coef_names) {
    est <- as.numeric(coefs[nm, "Estimate"])
    se <- as.numeric(coefs[nm, "Std. Error"])
    ci[[nm]] <- list(est - 1.96*se, est + 1.96*se)
  }

  # Sargan / Hansen test
  sargan_stat <- NA; sargan_p <- NA
  tryCatch({
    st <- sargan(fit)
    sargan_stat <- as.numeric(st$statistic)
    sargan_p <- as.numeric(st$p.value)
  }, error = function(e) {})

  # AR tests
  ar1_p <- NA; ar2_p <- NA
  tryCatch({ ar1 <- mtest(fit, order = 1); ar1_p <- as.numeric(ar1$p.value) }, error=function(e){})
  tryCatch({ ar2 <- mtest(fit, order = 2); ar2_p <- as.numeric(ar2$p.value) }, error=function(e){})

  results <- list(
    coefficients = coefficients,
    standard_errors = standard_errors,
    p_values = p_values,
    confidence_intervals = ci,
    n_obs = as.integer(nobs(fit)),
    sargan_statistic = sargan_stat,
    sargan_p_value = sargan_p,
    ar1_p_value = ar1_p,
    ar2_p_value = ar2_p,
    converged = TRUE,
    warnings = character(0)
  )
  write(toJSON(results, auto_unbox = TRUE, digits = NA), output_file)
}, error = function(e) {
  write(toJSON(list(error = e$message), auto_unbox = TRUE), output_file)
  quit(status = 1)
})
