#!/usr/bin/env Rscript
# Référence R pour T22.2 — Test de racine unitaire ADF (tseries::adf.test).
# Rejouer depuis la racine du dépôt :
#   Rscript tests/benchmarks/adf_test.R [fichier_json_de_sortie]
# Les valeurs sont stockées dans tests/benchmarks/adf_test.json et ne sont
# jamais recalculées lors de l'exécution des tests (V2 §6.3).

suppressPackageStartupMessages(library(jsonlite))
suppressPackageStartupMessages(library(tseries))

args <- commandArgs(trailingOnly = TRUE)
out_path <- if (length(args) >= 1) args[[1]] else "tests/benchmarks/adf_test.json"

df <- read.csv("tests/benchmarks/data/timeseries_multivariate.csv")
x <- df$rw
n <- length(x)
# Valeur par défaut de tseries::adf.test : k = trunc((n - 1)^(1/3)).
k <- trunc((n - 1)^(1/3))

fit <- tseries::adf.test(x, k = k)

result <- list(
  method_id = "adf_test",
  dataset = "tests/benchmarks/data/timeseries_multivariate.csv",
  r_version = R.version.string,
  r_function = "tseries::adf.test",
  r_script = "tests/benchmarks/adf_test.R",
  params = list(
    time = "date",
    value = "rw",
    regression = "ct",
    maxlag = k,
    autolag = "none"
  ),
  expected = list(
    statistic = as.numeric(fit$statistic),
    lag_order = as.numeric(fit$parameter),
    p_value_r = as.numeric(fit$p.value),
    decision_r_5pct = as.character(
      if (fit$p.value < 0.05) "reject_unit_root" else "fail_to_reject_unit_root"
    )
  ),
  rtol = 1e-6,
  tolerance_rationale = paste(
    "La statistique ADF est calculée par la même régression auxiliaire",
    "(régression 'ct' : constante + tendance, k = trunc((n-1)^(1/3)) = 4",
    "décalages, équivalent à statsmodels adfuller(regression='ct',",
    "maxlag=4, autolag=None)). Elle concorde à la précision flottante près,",
    "d'où rtol=1e-6 sur la statistique et le nombre de décalages.",
    "Les p-values diffèrent (R : 0.6026, statsmodels : 0.6351) car",
    "tseries::adf.test interpole une table finie de Dickey-Fuller selon la",
    "taille d'échantillon, tandis que statsmodels utilise la surface de",
    "réponse de MacKinnon (1994, 2010). Les deux concluent à la",
    "non-stationnarité (p > 0,05) ; la p-value n'est comparée que par sa",
    "décision au seuil 5 %, pas numériquement."
  )
)

writeLines(
  toJSON(result, auto_unbox = TRUE, digits = NA, pretty = TRUE),
  out_path
)
