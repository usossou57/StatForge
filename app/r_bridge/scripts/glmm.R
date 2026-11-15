# app/r_bridge/scripts/glmm.R
# Modèle Linéaire Généralisé à Effets Mixtes (GLMM) via lme4

library(jsonlite)
library(lme4)

# 1. Lecture des arguments
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) {
  stop("Usage: Rscript glmm.R <input.json> <output.json>")
}
input_file <- args[1]
output_file <- args[2]

# 2. Chargement des données et paramètres
input_data <- fromJSON(input_file)
df <- as.data.frame(input_data$data)
outcome <- input_data$outcome
fixed <- input_data$fixed
group <- input_data$group
family_str <- input_data$family

# 3. Construction de la formule
fixed_formula <- paste(fixed, collapse = " + ")
formula_str <- paste(outcome, "~", fixed_formula, "+ (1 |", group, ")")
formula_obj <- as.formula(formula_str)

# 4. Ajustement du modèle
# On utilise glmer avec la famille demandée
model <- tryCatch({
  glmer(formula_obj, data = df, family = family_str, control = glmerControl(optimizer = "bobyqa"))
}, error = function(e) {
  list(error = paste("Erreur d'ajustement glmer:", e$message))
})

if ("error" %in% names(model)) {
  write_json(model, output_file, auto_unbox = TRUE)
  quit(status = 0)
}

# 5. Extraction des résultats
summ <- summary(model)
coefs <- summ$coefficients

# Pour les GLMM, lme4 fournit des tests z et p-values dans le summary
results <- list(
  converged = model@optinfo$conv$opt == 0,
  coefficients = as.list(coefs[, "Estimate"]),
  standard_errors = as.list(coefs[, "Std. Error"]),
  z_values = as.list(coefs[, "z value"]),
  p_values = as.list(coefs[, "Pr(>|z|)"]),  # ← CORRECTION ICI (coefs au lieu de co8)
  log_likelihood = as.numeric(logLik(model)),
  aic = as.numeric(AIC(model)),
  bic = as.numeric(BIC(model)),
  n_obs = as.integer(nobs(model)),
  n_groups = as.integer(ngrps(model)[[1]]),
  variance_group = as.numeric(VarCorr(model)[[1]]),
  warning = ifelse(model@optinfo$conv$opt != 0, "Le modèle n'a pas convergé de manière optimale", NA)
)

# 6. Écriture de la sortie
write_json(results, output_file, auto_unbox = TRUE, na = "null")