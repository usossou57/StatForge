#!/usr/bin/env Rscript
# Méta-analyse via metafor::rma
# Usage : Rscript meta_analysis.R input.csv output.json params.json

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3) {
  stop("Usage: Rscript meta_analysis.R input.csv output.json params.json")
}
input_csv <- args[1]
output_json <- args[2]
params_json <- args[3]

.libPaths(c("/tmp/opencode/Rlib", .libPaths()))
suppressPackageStartupMessages({
  library(metafor)
  library(jsonlite)
})

main <- function() {
  df <- read.csv(input_csv, stringsAsFactors = FALSE, check.names = FALSE)
  params <- fromJSON(
    paste(readLines(params_json, warn = FALSE), collapse = "\n"),
    simplifyDataFrame = TRUE
  )

  effect_col <- as.character(params$effect)
  variance_col <- params$variance
  se_col <- params$se
  method <- as.character(params$method)
  model <- as.character(params$model)

  yi <- as.numeric(df[[effect_col]])
  if (!is.null(variance_col) && !is.na(variance_col) && nzchar(as.character(variance_col))) {
    vi <- as.numeric(df[[as.character(variance_col)]])
    fit <- rma(yi = yi, vi = vi, method = method)
  } else {
    sei <- as.numeric(df[[as.character(se_col)]])
    fit <- rma(yi = yi, sei = sei, method = method)
  }

  out <- list(
    estimate = as.numeric(fit$b[1, 1]),
    se = as.numeric(fit$se),
    ci_lb = as.numeric(fit$ci.lb),
    ci_ub = as.numeric(fit$ci.ub),
    pval = as.numeric(fit$pval),
    zval = as.numeric(ifelse(is.null(fit$zval), fit$tval, fit$zval)),
    tau2 = as.numeric(fit$tau2),
    tau2_se = if (is.null(fit$se.tau2)) NA_real_ else as.numeric(fit$se.tau2),
    i2 = as.numeric(fit$I2),
    h2 = as.numeric(fit$H2),
    q = as.numeric(fit$QE),
    q_df = as.numeric(fit$k - fit$p),
    q_pval = as.numeric(fit$QEp),
    k = as.integer(fit$k),
    method = as.character(fit$method),
    model = model,
    weights = as.numeric(weights(fit)),
    yi = as.numeric(fit$yi),
    vi = as.numeric(fit$vi),
    r_version = R.version.string,
    metafor_version = as.character(packageVersion("metafor"))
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
