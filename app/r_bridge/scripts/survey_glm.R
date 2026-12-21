#!/usr/bin/env Rscript
# Modèle linéaire généralisé pour enquête (survey::svyglm)
# Usage : Rscript survey_glm.R input.csv output.json params.json

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3) {
  stop("Usage: Rscript survey_glm.R input.csv output.json params.json")
}
input_csv <- args[1]
output_json <- args[2]
params_json <- args[3]

suppressPackageStartupMessages({
  library(survey)
  library(jsonlite)
})

main <- function() {
  df <- read.csv(input_csv, stringsAsFactors = FALSE, check.names = FALSE)
  params <- fromJSON(paste(readLines(params_json, warn = FALSE), collapse = "\n"))
  design_params <- params$design

  outcome <- params$outcome
  predictors <- as.character(params$predictors)
  family_name <- params$family

  # Convertir les variables catégorielles en facteurs AVANT le design.
  if (is.character(df[[outcome]])) {
    df[[outcome]] <- factor(df[[outcome]])
  }
  for (p in predictors) {
    if (is.character(df[[p]])) {
      df[[p]] <- factor(df[[p]])
    }
  }

  make_formula <- function(col) {
    if (is.null(col) || length(col) == 0 || is.na(col) ||
        !nzchar(as.character(col))) {
      return(NULL)
    }
    as.formula(paste0("~", col))
  }

  ids <- make_formula(design_params$cluster)
  if (is.null(ids)) ids <- ~1
  strata_f <- make_formula(design_params$strata)
  weights_f <- make_formula(design_params$weight)
  fpc_f <- make_formula(design_params$fpc)
  nest_flag <- isTRUE(design_params$nest)

  des <- svydesign(
    ids = ids,
    strata = strata_f,
    weights = weights_f,
    fpc = fpc_f,
    nest = nest_flag,
    data = df
  )

  fam <- switch(
    family_name,
    gaussian = gaussian(),
    binomial = binomial(),
    quasibinomial = quasibinomial(),
    poisson = poisson(),
    quasipoisson = quasipoisson(),
    Gamma = Gamma(),
    "inverse.gaussian" = inverse.gaussian(),
    stop(paste("Famille inconnue :", family_name))
  )

  formula_obj <- as.formula(
    paste(outcome, "~", paste(predictors, collapse = " + "))
  )

  fit_warnings <- character(0)
  fit <- withCallingHandlers(
    svyglm(formula_obj, design = des, family = fam),
    warning = function(w) {
      fit_warnings <<- c(fit_warnings, conditionMessage(w))
      invokeRestart("muffleWarning")
    }
  )

  summ <- summary(fit)
  coefs <- summ$coefficients
  if (is.null(dim(coefs))) {
    coefs <- t(as.matrix(coefs))
  }
  colnames(coefs) <- c("Estimate", "Std. Error", "t value", "Pr(>|t|)")
  rnames <- rownames(coefs)
  if (is.null(rnames)) {
    rnames <- paste0("term_", seq_len(nrow(coefs)))
  }
  rnames[is.na(rnames) | rnames == ""] <- paste0(
    "term_", which(is.na(rnames) | rnames == "")
  )

  est_vals <- as.numeric(coefs[, "Estimate"])
  se_vals <- as.numeric(coefs[, "Std. Error"])
  t_vals <- as.numeric(coefs[, "t value"])
  p_vals <- as.numeric(coefs[, "Pr(>|t|)"])

  to_named_list <- function(values, names_vec) {
    out <- as.list(as.numeric(values))
    names(out) <- names_vec
    out
  }

  ci_mat <- confint(fit)
  if (is.null(dim(ci_mat))) {
    ci_mat <- matrix(ci_mat, nrow = 1)
  }
  ci_names <- rownames(ci_mat)
  if (is.null(ci_names)) ci_names <- rnames
  ci_list <- list()
  for (i in seq_along(ci_names)) {
    nm <- ci_names[[i]]
    ci_list[[nm]] <- list(
      as.numeric(ci_mat[i, 1]),
      as.numeric(ci_mat[i, 2])
    )
  }

  dispersion_val <- NA_real_
  disp_obj <- summ$dispersion
  if (!is.null(disp_obj)) {
    if (is.matrix(disp_obj) || is.data.frame(disp_obj)) {
      dispersion_val <- as.numeric(disp_obj[1, 1])
    } else {
      dispersion_val <- as.numeric(disp_obj[[1]])
    }
  }

  aic_val <- NA_real_
  aic_obj <- AIC(fit)
  if (length(aic_obj) > 0) {
    if (!is.null(names(aic_obj)) && "AIC" %in% names(aic_obj)) {
      aic_val <- as.numeric(aic_obj[["AIC"]])
    } else {
      aic_val <- as.numeric(aic_obj[[1]])
    }
  }

  converged <- isTRUE(fit$converged)

  results <- list(
    coefficients = to_named_list(est_vals, rnames),
    standard_errors = to_named_list(se_vals, rnames),
    t_values = to_named_list(t_vals, rnames),
    p_values = to_named_list(p_vals, rnames),
    confidence_intervals = ci_list,
    n_obs = as.integer(nrow(df)),
    family = fit$family$family,
    link = fit$family$link,
    deviance = as.numeric(fit$deviance),
    null_deviance = as.numeric(fit$null.deviance),
    df_residual = as.numeric(fit$df.residual),
    df_null = as.numeric(fit$df.null),
    dispersion = dispersion_val,
    aic = aic_val,
    converged = converged,
    warnings = as.character(fit_warnings),
    r_version = R.version.string,
    survey_version = as.character(packageVersion("survey"))
  )

  write_json(results, output_json, auto_unbox = TRUE, na = "null", digits = NA)
}

tryCatch(
  main(),
  error = function(e) {
    write_json(
      list(error = conditionMessage(e)),
      output_json,
      auto_unbox = TRUE
    )
    quit(status = 0)
  }
)
