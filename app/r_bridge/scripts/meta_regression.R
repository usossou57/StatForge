#!/usr/bin/env Rscript
# Méta-régression via metafor::rma(mods=...)
# Usage : Rscript meta_regression.R input.csv output.json params.json

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3) stop("Usage: Rscript meta_regression.R input.csv output.json params.json")
input_csv <- args[1]; output_json <- args[2]; params_json <- args[3]
.libPaths(c("/tmp/opencode/Rlib", .libPaths()))
suppressPackageStartupMessages({ library(metafor); library(jsonlite) })

main <- function() {
  df <- read.csv(input_csv, stringsAsFactors = FALSE, check.names = FALSE)
  params <- fromJSON(paste(readLines(params_json, warn = FALSE), collapse = "\n"), simplifyDataFrame = TRUE)
  yi <- as.numeric(df[[as.character(params$effect)]])
  method <- as.character(params$method)
  moderators <- as.character(params$moderators)
  formula_str <- paste("~", paste(moderators, collapse = " + "))
  mods <- as.formula(formula_str)

  if (!is.null(params$variance) && !is.na(params$variance) && nzchar(as.character(params$variance))) {
    vi <- as.numeric(df[[as.character(params$variance)]])
    fit <- rma(yi = yi, vi = vi, mods = mods, data = df, method = method)
  } else {
    sei <- as.numeric(df[[as.character(params$se)]])
    fit <- rma(yi = yi, sei = sei, mods = mods, data = df, method = method)
  }

  coefs <- data.frame(
    term = rownames(fit$b),
    estimate = as.numeric(fit$b[,1]),
    se = as.numeric(fit$se),
    zval = as.numeric(fit$zval),
    pval = as.numeric(fit$pval),
    ci_lb = as.numeric(fit$ci.lb),
    ci_ub = as.numeric(fit$ci.ub),
    stringsAsFactors = FALSE
  )

  out <- list(
    coefficients = coefs,
    tau2 = as.numeric(fit$tau2),
    i2 = as.numeric(fit$I2),
    h2 = as.numeric(fit$H2),
    r2 = as.numeric(fit$R2),
    q = as.numeric(fit$QE),
    q_df = as.numeric(fit$k - fit$parms),
    q_pval = as.numeric(fit$QEp),
    qm = as.numeric(fit$QM),
    qm_df = as.integer(fit$m),
    qm_pval = as.numeric(fit$QMp),
    k = as.integer(fit$k),
    method = as.character(fit$method),
    r_version = R.version.string,
    metafor_version = as.character(packageVersion("metafor"))
  )
  write_json(out, output_json, auto_unbox = TRUE, na = "null", digits = NA)
}
tryCatch(main(), error = function(e) {
  write_json(list(error = conditionMessage(e)), output_json, auto_unbox = TRUE)
  quit(status = 0)
})
