# app/r_bridge/scripts/sem.R
# CFA/SEM via lavaan

library(jsonlite)
library(lavaan)

# 1. Lecture des arguments
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) {
  stop("Usage: Rscript sem.R <input.json> <output.json>")
}
input_file <- args[1]
output_file <- args[2]

# 2. Chargement des données et paramètres
input_data <- fromJSON(input_file)
df <- as.data.frame(input_data$data)
model_syntax <- input_data$model_syntax
estimator <- input_data$estimator
missing <- input_data$missing
model_type <- input_data$type

# 3. Ajustement du modèle
model <- tryCatch({
  if (model_type == "cfa") {
    lavaan::cfa(
      model = model_syntax,
      data = df,
      estimator = estimator,
      missing = missing,
    )
  } else if (model_type == "sem") {
    lavaan::sem(
      model = model_syntax,
      data = df,
      estimator = estimator,
      missing = missing,
    )
  } else {
    stop("Type de modèle inconnu : ", model_type)
  }
}, error = function(e) {
  list(error = paste("Erreur d'ajustement lavaan:", e$message))
})

if ("error" %in% names(model)) {
  write_json(model, output_file, auto_unbox = TRUE)
  quit(status = 0)
}

# 4. Extraction des résultats
fit <- model
summ <- summary(fit, standardized = TRUE, fit.measures = TRUE, rsquare = TRUE)

# Paramètres
pe <- parameterEstimates(fit, standardized = TRUE)
lhs <- pe$lhs
op <- pe$op
rhs <- pe$rhs
est <- pe$est
se <- pe$se
z <- pe$z
pvalue <- pe$pvalue
ci_lower <- pe$ci.lower
ci_upper <- pe$ci.upper
std_lv <- pe$std.lv
std_all <- pe$std.all

# Indices d'ajustement
fit_measures <- fitMeasures(fit, c(
  "chisq", "df", "pvalue", "cfi", "tli", "rmsea",
  "rmsea.ci.lower", "rmsea.ci.upper", "srmr", "aic", "bic"
))

# Convergence
converged <- fit@Fit@converged

# R² pour variables endogènes (SEM)
r_square <- inspect(fit, "r2")

# Effets indirects (SEM seulement)
indirect_label <- character(0)
indirect_est <- numeric(0)
indirect_se <- numeric(0)
indirect_z <- numeric(0)
indirect_pvalue <- numeric(0)
indirect_ci_lower <- numeric(0)
indirect_ci_upper <- numeric(0)

# Préparer les résultats
results <- list(
  converged = converged,
  parameters = as.list(est),
  standard_errors = as.list(se),
  p_values = as.list(pvalue),
  lhs = as.list(lhs),
  op = as.list(op),
  rhs = as.list(rhs),
  z = as.list(z),
  pvalue = as.list(pvalue),
  ci_lower = as.list(ci_lower),
  ci_upper = as.list(ci_upper),
  std_lv = as.list(std_lv),
  std_all = as.list(std_all),
  chisq = as.numeric(fit_measures["chisq"]),
  df = as.integer(fit_measures["df"]),
  p_value_chisq = as.numeric(fit_measures["pvalue"]),
  cfi = as.numeric(fit_measures["cfi"]),
  tli = as.numeric(fit_measures["tli"]),
  rmsea = as.numeric(fit_measures["rmsea"]),
  rmsea_ci_lower = as.numeric(fit_measures["rmsea.ci.lower"]),
  rmsea_ci_upper = as.numeric(fit_measures["rmsea.ci.upper"]),
  srmr = as.numeric(fit_measures["srmr"]),
  aic = as.numeric(fit_measures["aic"]),
  bic = as.numeric(fit_measures["bic"]),
  n_obs = as.integer(nobs(fit)),
  n_params = as.integer(length(est)),
  warning = if (!converged) "Le modèle n'a pas convergé de manière optimale" else NA,
)

# Pour SEM : effets indirects
if (exists("indirect")) {
  # lavaan peut calculer effets indirects via := dans la syntaxe
  # Pour l'instant, on laisse vide
}

# 6. Écriture de la sortie
write_json(results, output_file, auto_unbox = TRUE, na = "null")