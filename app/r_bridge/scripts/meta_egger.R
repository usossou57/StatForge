#!/usr/bin/env Rscript
# Test d'Egger (biais de publication) via metafor::regtest
# Usage : Rscript meta_egger.R input.csv output.json params.json

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3) stop("Usage: Rscript meta_egger.R input.csv output.json params.json")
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
  eg <- regtest(fit)
  limit_b <- NA_real_
  limit_ci_lb <- as.numeric(eg$ci.lb)
  limit_ci_ub <- as.numeric(eg$ci.ub)
  if (!is.null(eg$fit) && !is.null(eg$fit$b)) {
    limit_b <- as.numeric(eg$fit$b[1])
  }
  out <- list(
    zval = as.numeric(eg$zval),
    pval = as.numeric(eg$pval),
    dfs = if (is.null(eg$dfs) || length(eg$dfs) == 0 || is.na(eg$dfs)) NA_real_ else as.numeric(eg$dfs),
    model = as.character(eg$model),
    predictor = as.character(eg$predictor),
    limit_b = limit_b,
    limit_ci_lb = limit_ci_lb,
    limit_ci_ub = limit_ci_ub,
    k = as.integer(fit$k),
    r_version = R.version.string,
    metafor_version = as.character(packageVersion("metafor"))
  )
  write_json(out, output_json, auto_unbox = TRUE, na = "null", digits = NA)
}
tryCatch(main(), error = function(e) {
  write_json(list(error = conditionMessage(e)), output_json, auto_unbox = TRUE)
  quit(status = 0)
})
