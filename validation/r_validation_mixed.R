# Validation R pour modèles à effets mixtes (LMM)

# Charger les données générées par Python
df <- read.csv("validation/data_mixed_python.csv")

# S'assurer que group est un facteur
df$group <- as.factor(df$group)

# ============================================================================
# Modèle à Effets Mixtes Linéaire (LMM)
# ============================================================================
cat("=== MODÈLE À EFFETS MIXTES (LMM) ===\n")
library(lme4)
fit_lmm <- lmer(y ~ x1 + x2 + (1|group), data = df, REML = TRUE)
print(summary(fit_lmm))

cat("\n=== Effets Fixes (Fixed Effects) ===\n")
print(fixef(fit_lmm))

cat("\n=== Composantes de Variance (Random Effects) ===\n")
print(VarCorr(fit_lmm))

cat("\n=== Métriques ===\n")
cat("Log-Likelihood:", as.numeric(logLik(fit_lmm)), "\n")
cat("AIC:", AIC(fit_lmm), "\n")
cat("BIC:", BIC(fit_lmm), "\n")
cat("N obs:", nobs(fit_lmm), "\n")
cat("N groups:", ngrps(fit_lmm), "\n")

# Calcul manuel de l'ICC pour validation
vc <- as.data.frame(VarCorr(fit_lmm))
var_group <- vc$vcov[vc$grp == "group"]
var_residual <- vc$vcov[vc$grp == "Residual"]
icc <- var_group / (var_group + var_residual)
cat("\n=== ICC Calculé ===\n")
cat("ICC:", icc, "\n") 