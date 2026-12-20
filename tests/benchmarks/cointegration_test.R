#!/usr/bin/env Rscript
# Référence R pour T22.2 — Test de cointégration (urca::ca.jo, Engle-Granger).
# Rejouer depuis la racine du dépôt :
#   Rscript tests/benchmarks/cointegration_test.R [fichier_json_de_sortie]
# Les valeurs sont stockées dans tests/benchmarks/cointegration_test.json et
# ne sont jamais recalculées lors de l'exécution des tests (V2 §6.3).

suppressPackageStartupMessages(library(jsonlite))
suppressPackageStartupMessages(library(urca))

args <- commandArgs(trailingOnly = TRUE)
out_path <- if (length(args) >= 1) {
  args[[1]]
} else {
  "tests/benchmarks/cointegration_test.json"
}

df <- read.csv("tests/benchmarks/data/timeseries_multivariate.csv")

# ── Johansen (référence principale : urca::ca.jo) ──────────────────────────
# statsmodels coint_johansen(det_order=0, k_ar_diff=1) correspond à
# urca::ca.jo(..., ecdet="none", K=2) : K = k_ar_diff + 1, et urca inclut un
# terme constant non restreint lorsque ecdet="none" (équivalent au détrempage
# par constante de statsmodels det_order=0).
data <- as.matrix(df[, c("y", "x", "rw")])
K <- 2L
jo_trace <- urca::ca.jo(data, type = "trace", ecdet = "none", K = K)
jo_eigen <- urca::ca.jo(data, type = "eigen", ecdet = "none", K = K)

# urca ordonne les hypothèses de r = (n - 1) à r = 0 ; on inverse pour
# aligner sur statsmodels (r = 0, 1, ..., n - 1).
trace_stat <- rev(as.numeric(jo_trace@teststat))
eigen_stat <- rev(as.numeric(jo_eigen@teststat))
trace_cval <- jo_trace@cval[nrow(jo_trace@cval):1, , drop = FALSE]
eigen_cval <- jo_eigen@cval[nrow(jo_eigen@cval):1, , drop = FALSE]

trace_reject_5pct <- trace_stat > trace_cval[, "5pct"]
rank_5pct <- if (all(trace_reject_5pct)) {
  length(trace_stat)
} else {
  which(!trace_reject_5pct)[1] - 1L
}

# ── Engle-Granger (complément : OLS + ADF sur résidus) ────────────────────
# statsmodels coint(trend="c", maxlag=4, autolag=None) : régression OLS
# y ~ x (avec constante), puis ADF sans terme déterministe sur les résidus
# avec 4 décalages fixés. urca::ur.df(type="none", lags=4) reproduit cette
# régression auxiliaire ; sa p-value standard (unit root) n'est pas valide
# pour un test de cointégration et n'est donc pas stockée comme attendu.
ols <- lm(y ~ x, data = df)
residuals_eg <- residuals(ols)
eg_adf <- urca::ur.df(residuals_eg, type = "none", lags = 4L)
eg_stat <- as.numeric(eg_adf@teststat[1])

result <- list(
  method_id = "cointegration_test",
  dataset = "tests/benchmarks/data/timeseries_multivariate.csv",
  r_version = R.version.string,
  r_function = "urca::ca.jo",
  r_script = "tests/benchmarks/cointegration_test.R",
  params = list(
    johansen = list(
      time = "date",
      variables = c("y", "x", "rw"),
      method = "johansen",
      trend = "c",
      k_ar_diff = 1L
    ),
    engle_granger = list(
      time = "date",
      variables = c("y", "x"),
      method = "engle_granger",
      trend = "c",
      maxlag = 4L,
      autolag = "none"
    )
  ),
  expected = list(
    johansen = list(
      trace_statistic = trace_stat,
      max_eigen_statistic = eigen_stat,
      cointegration_rank = rank_5pct
    ),
    engle_granger = list(
      statistic = eg_stat
    )
  ),
  r_critical_values_documentation = list(
    johansen_trace_10_5_1 = unname(trace_cval),
    johansen_eigen_10_5_1 = unname(eigen_cval)
  ),
  rtol = 1e-6,
  tolerance_rationale = paste(
    "Johansen : les statistiques de trace et de valeur propre maximale sont",
    "obtenues par le même problème aux valeurs propres sur les mêmes données",
    "et concorde à la précision flottante près (rtol=1e-6), de même que le",
    "rang au seuil 5 %. Les valeurs critiques ne sont pas comparées",
    "numériquement : statsmodels utilise les tables de MacKinnon, Haug et",
    "Michelis (1996), urca celles d'Osterwald-Lenum (1992) ; elles sont",
    "stockées pour documentation et conduisent au même rang (1).",
    "Engle-Granger : la statistique ADF sur les résidus OLS est identique",
    "(rtol=1e-6). urca::ur.df fournit des p-values de racine unitaire",
    "standard, non valides pour un test de cointégration ; statsmodels",
    "utilise les surfaces de MacKinnon (1994, 2010) pour la p-value et les",
    "valeurs critiques EG, non comparées à R et vérifiées par leurs",
    "propriétés dans les tests Python."
  )
)

writeLines(
  toJSON(result, auto_unbox = TRUE, digits = NA, pretty = TRUE),
  out_path
)
