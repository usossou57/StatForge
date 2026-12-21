"""g-computation (standardisation) pour inférence causale (Phase 24 T24.4).

Estime ATE/ATT en modélisant E[Y|T,X], puis en moyennant les prédictions
contrefactuelles sous traitement et sous contrôle.

Hypothèses d'identification (à afficher, jamais à valider automatiquement) :
ignorabilité conditionnelle, positivité, SUTVA/consistance, bonne spécification
du modèle de résultat.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.errors import InvalidMethodInputError
from app.results.codegen import register_codegen
from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, register_method

CAUSAL_WARNINGS = [
    "Hypothèse d'identification : ignorabilité conditionnelle (absence de confusion non mesurée).",
    "Hypothèse d'identification : positivité/chevauchement.",
    "Hypothèse d'identification : SUTVA/consistance.",
    "Hypothèse de modélisation : le modèle de résultat est correctement spécifié.",
    "Résultat associatif sous ces hypothèses ; ne constitue pas une preuve causale.",
]

GCOMP_SPEC = MethodSpec(
    method_id="g_computation",
    label_fr="g-computation (standardisation)",
    family="causal",
    engine="python",
    outcome_types=["continuous", "binary"],
    predictor_types=["continuous", "binary", "categorical"],
    min_sample_size=20,
    assumptions=list(CAUSAL_WARNINGS),
    reference_impl="statsmodels GLM/OLS + standardisation",
    r_reference="marginaleffects / stdReg",
    phase=24,
    extra=None,
    default_params={"family": "gaussian"},
)


def _validate_binary_treatment(df: pd.DataFrame, treatment: str) -> pd.Series:
    if treatment not in df.columns:
        raise InvalidMethodInputError(f"Colonne treatment '{treatment}' absente des données.")
    s = df[treatment]
    if s.isna().any():
        raise InvalidMethodInputError(f"La variable de traitement '{treatment}' contient des valeurs manquantes.")
    unique = set(pd.Series(s.unique()).dropna().tolist())
    if unique.issubset({0, 1}):
        return s.astype(int)
    if len(unique) != 2:
        raise InvalidMethodInputError(f"La variable de traitement '{treatment}' doit être binaire.")
    ordered = sorted(unique, key=lambda x: str(x))
    return s.map({ordered[0]: 0, ordered[1]: 1}).astype(int)


def _prepare(df: pd.DataFrame, treatment: str, outcome: str, covariates: list[str]):
    if not isinstance(df, pd.DataFrame):
        raise InvalidMethodInputError("Le paramètre 'df' doit être un pandas DataFrame.")
    for col, role in [(treatment, "treatment"), (outcome, "outcome")]:
        if col not in df.columns:
            raise InvalidMethodInputError(f"Colonne {role} '{col}' absente des données.")
    if not isinstance(covariates, list) or not covariates:
        raise InvalidMethodInputError("Le paramètre 'covariates' doit contenir au moins une colonne.")
    for cov in covariates:
        if cov not in df.columns:
            raise InvalidMethodInputError(f"Colonne covariate '{cov}' absente des données.")
    cols = [treatment, outcome, *covariates]
    clean = df[cols].dropna().copy()
    if len(clean) < 20:
        raise InvalidMethodInputError("Pas assez d'observations complètes (minimum 20).")
    clean[treatment] = _validate_binary_treatment(clean, treatment)
    clean[outcome] = pd.to_numeric(clean[outcome], errors="coerce")
    if clean[outcome].isna().any():
        raise InvalidMethodInputError(f"La variable outcome '{outcome}' doit être numérique.")
    if clean[treatment].nunique() < 2:
        raise InvalidMethodInputError("Les deux groupes de traitement doivent être présents.")
    return clean


def _design_matrix(df: pd.DataFrame, treatment: str, covariates: list[str], treatment_value: int | None = None) -> pd.DataFrame:
    X = df[covariates].copy()
    cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    if cat_cols:
        X = pd.get_dummies(X, columns=cat_cols, drop_first=True, dtype=float)
    X = X.astype(float)
    tval = df[treatment] if treatment_value is None else treatment_value
    X.insert(0, treatment, float(tval) if isinstance(tval, (int, float)) else tval)
    X.insert(0, "_intercept", 1.0)
    return X.astype(float)


def _fit_predict(clean: pd.DataFrame, treatment: str, outcome: str, covariates: list[str], family: str):
    import statsmodels.api as sm

    y = clean[outcome].astype(float)
    X = _design_matrix(clean, treatment, covariates)
    family_norm = family.strip().lower()
    if family_norm in {"gaussian", "normal", "linear"}:
        model = sm.GLM(y, X, family=sm.families.Gaussian())
    elif family_norm in {"binomial", "logistic"}:
        model = sm.GLM(y, X, family=sm.families.Binomial())
    elif family_norm in {"poisson"}:
        model = sm.GLM(y, X, family=sm.families.Poisson())
    else:
        raise InvalidMethodInputError(f"Famille non supportée : '{family}'.")
    fit = model.fit()
    X1 = _design_matrix(clean, treatment, covariates, treatment_value=1)
    X0 = _design_matrix(clean, treatment, covariates, treatment_value=0)
    # align columns
    X1 = X1.reindex(columns=X.columns, fill_value=0.0)
    X0 = X0.reindex(columns=X.columns, fill_value=0.0)
    mu1 = np.asarray(fit.predict(X1), dtype=float)
    mu0 = np.asarray(fit.predict(X0), dtype=float)
    return mu1, mu0


def run_g_computation(
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
    covariates: list[str],
    family: str = "gaussian",
) -> AnalysisResult:
    """Estime ATE/ATT par g-computation."""
    clean = _prepare(df, treatment, outcome, covariates)
    mu1, mu0 = _fit_predict(clean, treatment, outcome, covariates, family)
    t = clean[treatment].to_numpy(dtype=int)
    ate = float(np.mean(mu1 - mu0))
    att = float(np.mean((mu1 - mu0)[t == 1]))

    rng = np.random.default_rng(0)
    boot_ate, boot_att = [], []
    n = len(clean)
    for _ in range(300):
        idx = rng.integers(0, n, size=n)
        sample = clean.iloc[idx]
        if sample[treatment].nunique() < 2:
            continue
        try:
            bmu1, bmu0 = _fit_predict(sample, treatment, outcome, covariates, family)
            bt = sample[treatment].to_numpy(dtype=int)
        except (ValueError, ZeroDivisionError, FloatingPointError, np.linalg.LinAlgError):
            continue
        boot_ate.append(float(np.mean(bmu1 - bmu0)))
        boot_att.append(float(np.mean((bmu1 - bmu0)[bt == 1])))
    ci_ate = (float(np.quantile(boot_ate, 0.025)), float(np.quantile(boot_ate, 0.975))) if boot_ate else None
    ci_att = (float(np.quantile(boot_att, 0.025)), float(np.quantile(boot_att, 0.975))) if boot_att else None

    return AnalysisResult(
        method=GCOMP_SPEC.method_id,
        dataset_id="",
        variables={treatment: {"role": "treatment"}, outcome: {"role": "outcome"}, **{c: {"role": "covariate"} for c in covariates}},
        sample_size=len(clean),
        preprocessing=[],
        estimates={"ate": ate, "att": att},
        standard_errors={},
        confidence_intervals={"ate": ci_ate, "att": ci_att},
        p_values={},
        model_metrics={"method_family": GCOMP_SPEC.family, "family": family, "n_treated": int((t == 1).sum()), "n_control": int((t == 0).sum())},
        diagnostics=[],
        warnings=list(CAUSAL_WARNINGS),
        assumptions_checked=list(GCOMP_SPEC.assumptions),
        generated_code=_generate_gcomp_code({"treatment": treatment, "outcome": outcome, "covariates": covariates, "family": family}),
        execution_log=[f"g-computation réalisée (family={family})."],
        software_versions={"statsmodels": "installed", "pandas": pd.__version__},
    )


def _generate_gcomp_code(params: dict[str, Any]) -> str:
    return f'''# g-computation (Phase 24)
import pandas as pd
from app.causal.gcomp import run_g_computation

df = pd.read_csv("donnees.csv")
result = run_g_computation(
    df,
    treatment={params.get("treatment")!r},
    outcome={params.get("outcome")!r},
    covariates={params.get("covariates")!r},
    family={params.get("family", "gaussian")!r},
)
print(result.estimates)
'''


register_method(GCOMP_SPEC, run_g_computation)
register_codegen(GCOMP_SPEC.method_id, _generate_gcomp_code)
