# Validation R pour GLMM

library(lme4)
library(jsonlite)

# Charger les données générées par Python
df <- read.csv("validation/data_glmm_python.csv")
df$group <- as.factor(df$group)

cat("=== GLMM BINOMIAL ===\n")
fit_glmm <- glmer(y_bin ~ x1 + x2 + (1 | group), data = df, family = binomial, control = glmerControl(optimizer = "bobyqa"))

print(summary(fit_glmm))

cat("\n=== Coefficients ===\n")
print(as.list(summary(fit_glmm)$coefficients[, "Estimate"]))

cat("\n=== Métriques ===\n")
cat("Log-Likelihood:", as.numeric(logLik(fit_glmm)), "\n")
cat("AIC:", AIC(fit_glmm), "\n")
cat("BIC:", BIC(fit_glmm), "\n")
cat("N obs:", nobs(fit_glmm), "\n")
cat("N groups:", ngrps(fit_glmm)[["group"]], "\n")
cat("Variance groupe:", as.numeric(VarCorr(fit_glmm)$group[1]), "\n")