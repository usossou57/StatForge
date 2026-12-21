#!/usr/bin/env Rscript
# Calibration des poids pour enquêtes (survey::postStratify / rake / calibrate)
# Usage : Rscript survey_calibration.R input.csv output.json params.json

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3) {
  stop("Usage: Rscript survey_calibration.R input.csv output.json params.json")
}
input_csv <- args[1]
output_json <- args[2]
params_json <- args[3]

.libPaths(c("/tmp/opencode/Rlib", .libPaths()))
suppressPackageStartupMessages({
  library(survey)
  library(jsonlite)
})

main <- function() {
  df <- read.csv(input_csv, stringsAsFactors = FALSE, check.names = FALSE)
  params <- fromJSON(
    paste(readLines(params_json, warn = FALSE), collapse = "\n"),
    simplifyDataFrame = TRUE
  )
  design_params <- params$design
  method <- as.character(params$method)

  categorical_vars <- as.character(params$categorical_vars)
  if (length(categorical_vars) > 0) {
    for (v in categorical_vars) {
      df[[v]] <- as.character(df[[v]])
    }
  }
  numeric_vars <- as.character(params$numeric_vars)
  if (length(numeric_vars) > 0) {
    for (v in numeric_vars) {
      df[[v]] <- as.numeric(df[[v]])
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

  warnings <- character(0)
  capture_warnings <- function(expr) {
    withCallingHandlers(
      expr,
      warning = function(w) {
        warnings <<- c(warnings, conditionMessage(w))
        invokeRestart("muffleWarning")
      }
    )
  }

  converged <- TRUE

  if (identical(method, "poststratification")) {
    strata_vars <- as.character(params$strata)
    pop <- as.data.frame(params$population, stringsAsFactors = FALSE)
    for (v in strata_vars) {
      pop[[v]] <- as.character(pop[[v]])
    }
    pop$Freq <- as.numeric(pop$Freq)
    strata_formula <- as.formula(
      paste("~", paste(strata_vars, collapse = " + "))
    )
    des_cal <- capture_warnings(
      postStratify(
        des,
        strata_formula,
        pop,
        partial = isTRUE(params$partial)
      )
    )
  } else if (identical(method, "raking")) {
    margins <- params$margins
    sample.margins <- list()
    population.margins <- list()
    margin_names <- names(margins)
    for (i in seq_along(margin_names)) {
      var <- as.character(margin_names[[i]])
      mapping <- margins[[var]]
      levels <- names(mapping)
      totals <- as.numeric(unlist(mapping, use.names = FALSE))
      pop <- data.frame(
        level = as.character(levels),
        Freq = totals,
        stringsAsFactors = FALSE
      )
      names(pop)[1] <- var
      sample.margins[[i]] <- as.formula(paste0("~", var))
      population.margins[[i]] <- pop
    }
    control <- list(
      maxit = as.integer(params$max_iterations),
      epsilon = as.numeric(params$epsilon),
      verbose = FALSE
    )
    des_cal <- capture_warnings(
      rake(
        des,
        sample.margins,
        population.margins,
        control = control
      )
    )
    if (any(grepl("did not converge", warnings, fixed = TRUE))) {
      converged <- FALSE
    }
  } else if (identical(method, "calibration")) {
    vars <- as.character(params$variables)
    formula_obj <- as.formula(
      paste("~", paste(vars, collapse = " + "))
    )
    population <- as.numeric(params$population)
    bounds <- params$bounds
    if (is.null(bounds) || length(bounds) == 0) {
      bounds <- c(-Inf, Inf)
    } else {
      bounds <- as.numeric(bounds)
    }
    calfun <- as.character(params$calibration_method)
    des_cal <- capture_warnings(
      calibrate(
        des,
        formula_obj,
        population,
        calfun = calfun,
        bounds = bounds,
        maxit = as.integer(params$max_iterations),
        epsilon = as.numeric(params$epsilon)
      )
    )
  } else {
    stop(paste("Méthode de calibration inconnue :", method))
  }

  w <- as.numeric(weights(des_cal))
  if (length(w) != nrow(df)) {
    stop("Le nombre de poids calibrés ne correspond pas au nombre de lignes.")
  }
  if (any(!is.finite(w))) {
    stop("Les poids calibrés contiennent des valeurs non finies.")
  }

  out <- list(
    weights = w,
    n_obs = as.integer(nrow(df)),
    converged = converged,
    warnings = as.character(warnings),
    r_version = R.version.string,
    survey_version = as.character(packageVersion("survey"))
  )
  write_json(out, output_json, auto_unbox = TRUE, na = "null", digits = NA)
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
