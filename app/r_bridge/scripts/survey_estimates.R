#!/usr/bin/env Rscript
# Estimations pondérées pour enquêtes (survey::svymean / svytotal / svyby)
# Usage : Rscript survey_estimates.R input.csv output.json params.json

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3) {
  stop("Usage: Rscript survey_estimates.R input.csv output.json params.json")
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

  stat <- params$statistic
  var <- params$variable
  domain <- params$domain
  if (is.null(domain) || length(domain) == 0 || is.na(domain) ||
      !nzchar(as.character(domain))) {
    domain <- NULL
  }

  # Préparer les colonnes dérivées AVANT de construire le design.
  if (!is.null(domain)) {
    df[[domain]] <- as.factor(df[[domain]])
  }

  indicator_col <- NULL
  if (identical(stat, "proportion")) {
    indicator_col <- params$indicator
    df[[indicator_col]] <- as.numeric(df[[indicator_col]])
  }

  cell_col <- NULL
  if (identical(stat, "crosstab")) {
    cell_col <- params$cell
    df[[cell_col]] <- as.factor(df[[cell_col]])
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

  variance_method <- params$variance_method
  if (is.null(variance_method) || length(variance_method) == 0 ||
      is.na(variance_method) || !nzchar(as.character(variance_method))) {
    variance_method <- params$method
  }
  if (is.null(variance_method) || length(variance_method) == 0 ||
      is.na(variance_method) || !nzchar(as.character(variance_method))) {
    variance_method <- "taylor"
  }
  variance_method <- tolower(as.character(variance_method))
  replicates <- params$replicates
  if (!is.null(replicates) && length(replicates) > 0 && !is.na(replicates)) {
    replicates <- as.integer(replicates)
  } else {
    replicates <- NULL
  }

  if (identical(variance_method, "bootstrap")) {
    if (is.null(replicates)) replicates <- 200L
    set.seed(42)
    des <- as.svrepdesign(des, type = "bootstrap", replicates = replicates)
  } else if (identical(variance_method, "jackknife")) {
    jk_type <- if (isTRUE(des$has.strata)) "JKn" else "JK1"
    des <- as.svrepdesign(des, type = jk_type)
  } else if (!identical(variance_method, "taylor")) {
    stop(paste("Méthode de variance inconnue :", variance_method))
  }

  z <- qnorm(0.975)
  rows <- list()

  add_row <- function(key, estimate, se, deff,
                      domain_val = NA_character_,
                      row_val = NA_character_,
                      col_val = NA_character_) {
    est <- as.numeric(estimate)
    s <- as.numeric(se)
    d <- if (is.null(deff) || length(deff) == 0) NA_real_ else as.numeric(deff)
    rows[[length(rows) + 1]] <<- data.frame(
      key = as.character(key),
      estimate = est,
      se = s,
      ci_lower = est - z * s,
      ci_upper = est + z * s,
      deff = d,
      domain = as.character(domain_val),
      row = as.character(row_val),
      col = as.character(col_val),
      stringsAsFactors = FALSE
    )
  }

  if (identical(stat, "mean") || identical(stat, "total")) {
    FUN <- if (identical(stat, "mean")) svymean else svytotal
    f <- as.formula(paste0("~", var))
    if (is.null(domain)) {
      fit <- FUN(f, des, deff = TRUE)
      est <- coef(fit)
      ses <- SE(fit)
      deffs <- attr(fit, "deff")
      if (is.null(deffs)) deffs <- rep(NA_real_, length(est))
      deffs <- as.numeric(deffs)
      nms <- names(est)
      for (i in seq_along(est)) {
        add_row(nms[[i]], est[[i]], ses[[i]], deffs[[i]])
      }
    } else {
      by_fit <- svyby(
        f, as.formula(paste0("~", domain)), des, FUN, deff = TRUE
      )
      dom_vals <- by_fit[[domain]]
      est_col <- var
      se_col <- if ("se" %in% names(by_fit)) "se" else paste0("se.", est_col)
      deff_col <- paste0("DEff.", est_col)
      for (i in seq_len(nrow(by_fit))) {
        dval <- as.character(dom_vals[[i]])
        key <- paste0(domain, "=", dval)
        deff_val <- if (deff_col %in% names(by_fit)) {
          by_fit[[deff_col]][[i]]
        } else {
          NA_real_
        }
        add_row(
          key, by_fit[[est_col]][[i]], by_fit[[se_col]][[i]], deff_val,
          domain_val = dval
        )
      }
    }
  } else if (identical(stat, "proportion")) {
    f <- as.formula(paste0("~", indicator_col))
    level_label <- params$level_label
    if (is.null(domain)) {
      fit <- svymean(f, des, deff = TRUE)
      deffs <- attr(fit, "deff")
      if (is.null(deffs)) deffs <- NA_real_
      key <- paste0(var, "=", level_label)
      add_row(key, coef(fit)[[1]], SE(fit)[[1]], as.numeric(deffs)[[1]])
    } else {
      by_fit <- svyby(
        f, as.formula(paste0("~", domain)), des, svymean, deff = TRUE
      )
      dom_vals <- by_fit[[domain]]
      est_col <- indicator_col
      se_col <- if ("se" %in% names(by_fit)) "se" else paste0("se.", est_col)
      deff_col <- paste0("DEff.", est_col)
      for (i in seq_len(nrow(by_fit))) {
        dval <- as.character(dom_vals[[i]])
        key <- paste0(domain, "=", dval, "|", var, "=", level_label)
        deff_val <- if (deff_col %in% names(by_fit)) {
          by_fit[[deff_col]][[i]]
        } else {
          NA_real_
        }
        add_row(
          key, by_fit[[est_col]][[i]], by_fit[[se_col]][[i]], deff_val,
          domain_val = dval
        )
      }
    }
  } else if (identical(stat, "crosstab")) {
    row_var <- params$row_variable
    col_var <- params$col_variable
    sep <- params$sep

    split_label <- function(label) {
      parts <- strsplit(label, sep, fixed = TRUE)[[1]]
      list(row = parts[[1]], col = parts[[2]])
    }

    if (is.null(domain)) {
      fit <- svymean(as.formula(paste0("~", cell_col)), des, deff = TRUE)
      est <- coef(fit)
      ses <- SE(fit)
      deffs <- attr(fit, "deff")
      if (is.null(deffs)) deffs <- rep(NA_real_, length(est))
      deffs <- as.numeric(deffs)
      nms <- names(est)
      for (i in seq_along(est)) {
        raw <- nms[[i]]
        if (startsWith(raw, cell_col)) {
          raw <- substring(raw, nchar(cell_col) + 1)
        }
        rc <- split_label(raw)
        key <- paste0(row_var, "=", rc$row, "|", col_var, "=", rc$col)
        add_row(
          key, est[[i]], ses[[i]], deffs[[i]],
          row_val = rc$row, col_val = rc$col
        )
      }
    } else {
      by_fit <- svyby(
        as.formula(paste0("~", cell_col)),
        as.formula(paste0("~", domain)),
        des, svymean, deff = TRUE
      )
      dom_vals <- by_fit[[domain]]
      cell_levels <- levels(df[[cell_col]])
      counts <- table(df[[domain]], df[[cell_col]])
      for (i in seq_len(nrow(by_fit))) {
        dval <- as.character(dom_vals[[i]])
        for (lev in cell_levels) {
          if (!(dval %in% rownames(counts)) ||
              !(lev %in% colnames(counts))) {
            next
          }
          if (as.numeric(counts[dval, lev]) <= 0) next
          est_col <- paste0(cell_col, lev)
          se_col <- paste0("se.", est_col)
          deff_col <- paste0("DEff.", est_col)
          if (!(est_col %in% names(by_fit))) next
          rc <- split_label(lev)
          key <- paste0(
            domain, "=", dval, "|",
            row_var, "=", rc$row, "|",
            col_var, "=", rc$col
          )
          deff_val <- if (deff_col %in% names(by_fit)) {
            by_fit[[deff_col]][[i]]
          } else {
            NA_real_
          }
          add_row(
            key, by_fit[[est_col]][[i]], by_fit[[se_col]][[i]], deff_val,
            domain_val = dval, row_val = rc$row, col_val = rc$col
          )
        }
      }
    }
  } else {
    stop(paste("Statistique inconnue :", stat))
  }

  variance_out <- list(method = variance_method)
  if (!is.null(replicates)) {
    variance_out$replicates <- as.integer(replicates)
  }
  if (inherits(des, "svyrep.design")) {
    variance_out$actual_replicates <- as.integer(length(des$rscales))
  }
  if (length(rows) == 0) {
    out <- list(
      rows = list(),
      n_obs = as.integer(nrow(df)),
      variance = variance_out,
      r_version = R.version.string,
      survey_version = as.character(packageVersion("survey"))
    )
  } else {
    rows_df <- do.call(rbind, rows)
    out <- list(
      rows = rows_df,
      n_obs = as.integer(nrow(df)),
      variance = variance_out,
      r_version = R.version.string,
      survey_version = as.character(packageVersion("survey"))
    )
  }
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
