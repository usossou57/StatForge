#!/usr/bin/env Rscript
# Trim-and-fill via metafor::trimfill
# Usage : Rscript meta_trimfill.R input.csv output.json params.json

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3) stop("Usage: Rscript meta_trimfill.R input.csv output.json params.json")
input_csv <- args[1]; output_json <- args[2]; params_json <- args[3]
.libPaths(c("/tmp/opencode/Rlib", .libPaths()))
suppressPackageStartupMessages({ library(metafor); library(jsonlite) })

main <- function() {
  df <- read.csv(input_csv, stringsAsFactors = FALSE, check.names = FALSE)
  params <- fromJSON(paste(readLines(params_json, warn = FALSE), collapse = "\n"), simplifyDataFrame = TRUE)
  yi <- as.numeric(df[[as.character(params$effect)]])
  method <- as.character(params$method)
  if (!is.null(params$variance) && !is.na(params$variance) && nzchar(as.character(params$variance))) {
    vi <- as.numeric(df[[as.character(params$variance)]])
    fit <- rma(yi = yi, vi = vi, method = method)
  } else {
    sei <- as.numeric(df[[as.character(params$se)]])
    fit <- rma(yi = yi, sei = sei, method = method)
  }
  tf <- trimfill(fit)
  fill <- as.logical(tf$fill)
  out <- list(
    estimate = as.numeric(tf$b[1, 1]),
    se = as.numeric(tf$se),
    ci_lb = as.numeric(tf$ci.lb),
    ci_ub = as.numeric(tf$ci.ub),
    pval = as.numeric(tf$pval),
    tau2 = as.numeric(tf$tau2),
    i2 = as.numeric(tf$I2),
    q = as.numeric(tf$QE),
    q_df = as.numeric(tf$k - tf$p),
    q_pval = as.numeric(tf$QEp),
    k = as.integer(tf$k),
    k0 = as.integer(tf$k0),
    side = as.character(tf$side),
    fill = as.logical(fill),
    yi = as.numeric(tf$yi),
    vi = as.numeric(tf$vi),
    r_version = R.version.string,
    metafor_version = as.character(packageVersion("metafor"))
  )
  write_json(out, output_json, auto_unbox = TRUE, na = "null", digits = NA)
}
tryCatch(main(), error = function(e) {
  write_json(list(error = conditionMessage(e)), output_json, auto_unbox = TRUE)
  quit(status = 0)
})
