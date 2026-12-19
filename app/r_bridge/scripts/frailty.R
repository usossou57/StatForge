# Modèle de Cox avec frailty (effets aléatoires) via survival::coxph
library(jsonlite)
library(survival)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) {
  stop("Usage: Rscript frailty.R <input.json> <output.json>")
}
input_file <- args[1]
output_file <- args[2]

input_data <- fromJSON(input_file)
df <- as.data.frame(input_data$data)
duration <- input_data$duration
event <- input_data$event
predictors <- input_data$predictors
cluster <- input_data$cluster
entry <- input_data$entry

fixed_formula <- paste(predictors, collapse = " + ")
if (length(fixed_formula) == 0 || fixed_formula == "") {
  fixed_formula <- "1"
}

if (!is.null(entry) && entry != "") {
  formula_str <- paste0("Surv(", entry, ", ", duration, ", ", event, ") ~ ", fixed_formula, " + frailty(", cluster, ")")
} else {
  formula_str <- paste0("Surv(", duration, ", ", event, ") ~ ", fixed_formula, " + frailty(", cluster, ")")
}
formula_obj <- as.formula(formula_str)

fit_warnings <- character(0)
model <- tryCatch({
  withCallingHandlers(
    coxph(formula_obj, data = df),
    warning = function(w) {
      fit_warnings <<- c(fit_warnings, conditionMessage(w))
      invokeRestart("muffleWarning")
    }
  )
}, error = function(e) {
  list(error = paste("Erreur d'ajustement coxph:", e$message))
})

if ("error" %in% names(model)) {
  write_json(model, output_file, auto_unbox = TRUE)
  quit(status = 0)
}

summ <- summary(model)
coefs <- summ$coefficients

# Forcer coefs à être une matrice, même s'il n'y a qu'un seul prédicteur
if (is.null(dim(coefs))) {
  coefs <- t(as.matrix(coefs))
}
coefs_df <- as.data.frame(coefs, stringsAsFactors = FALSE)
rnames <- rownames(coefs_df)
if (is.null(rnames)) {
  rnames <- paste0("term_", seq_len(nrow(coefs_df)))
}
rnames[is.na(rnames) | rnames == ""] <- paste0("term_", which(is.na(rnames) | rnames == ""))

# Ne conserver que les coefficients fixes estimés : la ligne frailty(...) a un coef NA
valid <- is.finite(coefs_df[["coef"]]) & !is.na(coefs_df[["se(coef)"]])
terms <- rnames[valid]

coef_vals <- as.numeric(coefs_df[["coef"]][valid])
se_vals <- as.numeric(coefs_df[["se(coef)"]][valid])

if ("z" %in% colnames(coefs_df)) {
  z_vals <- as.numeric(coefs_df[["z"]][valid])
} else {
  z_vals <- coef_vals / se_vals
}

if ("Pr(>|z|)" %in% colnames(coefs_df)) {
  p_vals <- as.numeric(coefs_df[["Pr(>|z|)"]][valid])
} else if ("p" %in% colnames(coefs_df)) {
  p_vals <- as.numeric(coefs_df[["p"]][valid])
} else {
  p_vals <- 2 * pnorm(-abs(z_vals))
}

to_named_list <- function(values, names_vec) {
  out <- as.list(as.numeric(values))
  names(out) <- names_vec
  out
}

# Variance empirique des effets aléatoires estimés (frailties par groupe)
frail_values <- if (!is.null(model$frail)) as.numeric(model$frail) else numeric(0)
variance_frailty <- if (length(frail_values) > 1) as.numeric(stats::var(frail_values)) else NA_real_
converged <- !any(grepl("converge|iteration", fit_warnings, ignore.case = TRUE))

results <- list(
  converged = converged,
  coefficients = to_named_list(coef_vals, terms),
  standard_errors = to_named_list(se_vals, terms),
  z_values = to_named_list(z_vals, terms),
  p_values = to_named_list(p_vals, terms),
  log_likelihood = as.numeric(logLik(model)),
  aic = as.numeric(AIC(model)),
  bic = as.numeric(BIC(model)),
  n_obs = as.integer(model$n),
  n_events = as.integer(model$nevent),
  variance_frailty = variance_frailty,
  n_groups = as.integer(length(unique(df[[cluster]]))),
  r_version = R.version.string,
  survival_version = as.character(utils::packageVersion("survival")),
  warning = if (length(fit_warnings) > 0) paste(unique(fit_warnings), collapse = " ; ") else NA_character_
)

write_json(results, output_file, auto_unbox = TRUE, na = "null", digits = NA)
