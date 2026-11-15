# Validation R pour modèles GEE

# Charger les données générées par Python
df <- read.csv("validation/data_gee_python.csv")

# ============================================================================
# GEE avec structure exchangeable (gaussian)
# ============================================================================
cat("=== GEE GAUSSIAN - EXCHANGEABLE ===\n")
library(geepack)
fit_gee_exch <- geeglm(y ~ x1 + x2, id = subject_id, data = df,
                       family = gaussian, corstr = "exchangeable")
print(summary(fit_gee_exch))

cat("\n=== Coefficients ===\n")
print(coef(fit_gee_exch))

cat("\n=== Erreurs Standards Robustes ===\n")
print(sqrt(diag(vcov(fit_gee_exch))))

cat("\n=== Paramètre de corrélation estimé ===\n")
print(fit_gee_exch$geese$alpha)

# ============================================================================
# GEE avec structure AR-1 (corstr = "ar1" dans geepack)
# ============================================================================
cat("\n=== GEE GAUSSIAN - AR1 ===\n")
fit_gee_ar1 <- geeglm(y ~ x1 + x2, id = subject_id, data = df,
                      family = gaussian, corstr = "ar1", waves = time)
print(summary(fit_gee_ar1))

cat("\n=== Coefficients ===\n")
print(coef(fit_gee_ar1))

cat("\n=== Paramètre AR-1 estimé ===\n")
print(fit_gee_ar1$geese$alpha)

# ============================================================================
# GEE avec structure independence
# ============================================================================
cat("\n=== GEE GAUSSIAN - INDEPENDENCE ===\n")
fit_gee_ind <- geeglm(y ~ x1 + x2, id = subject_id, data = df,
                      family = gaussian, corstr = "independence")
print(summary(fit_gee_ind))

cat("\n=== Coefficients ===\n")
print(coef(fit_gee_ind))