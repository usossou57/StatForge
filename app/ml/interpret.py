"""Interprétabilité ML (Phase 25 T25.5)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.errors import DependencyMissingError, InvalidMethodInputError
from app.ml.models import ML_WARNINGS, get_model
from app.ml.pipeline import build_preprocessor
from app.results.codegen import register_codegen
from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, register_method

TREE_MODELS = {"decision_tree", "random_forest", "gradient_boosting"}


def _prepare(df: pd.DataFrame, target: str, predictors: list[str], task: str):
    if not isinstance(df, pd.DataFrame):
        raise InvalidMethodInputError("Le paramètre 'df' doit être un pandas DataFrame.")
    if target not in df.columns:
        raise InvalidMethodInputError(f"Colonne target '{target}' absente des données.")
    if not isinstance(predictors, list) or not predictors:
        raise InvalidMethodInputError("Le paramètre 'predictors' doit contenir au moins une colonne.")
    for col in predictors:
        if col not in df.columns:
            raise InvalidMethodInputError(f"Colonne predictor '{col}' absente des données.")
    if target in predictors:
        raise InvalidMethodInputError("La cible ne doit pas figurer dans les prédicteurs.")
    task_norm = task.strip().lower()
    if task_norm not in {"classification", "regression"}:
        raise InvalidMethodInputError("task doit être 'classification' ou 'regression'.")
    clean = df[[target, *predictors]].dropna(subset=[target]).copy()
    if len(clean) < 20:
        raise InvalidMethodInputError("Pas assez d'observations complètes (minimum 20).")
    return clean, clean[predictors], clean[target], task_norm


def _build_pipeline(df: pd.DataFrame, predictors: list[str], model_id: str, task: str, params: dict[str, Any] | None, random_state: int):
    from sklearn.pipeline import Pipeline

    from app.data.models import DataDictionary, Variable

    variables = {}
    for col in predictors:
        series = df[col]
        dtype = "numeric" if pd.api.types.is_numeric_dtype(series) else "categorical"
        variables[col] = Variable(name=col, dtype=dtype)
    dd = DataDictionary(dataset_name="inferred", n_rows=len(df), n_columns=len(df.columns), variables=variables, source_path="", file_hash="")
    preprocessor = build_preprocessor(dd, predictors)
    model = get_model(model_id=model_id, task=task, params=params, random_state=random_state)
    return Pipeline(steps=[("preprocess", preprocessor), ("model", model)])


PERM_SPEC = MethodSpec(
    method_id="ml_permutation_importance",
    label_fr="Importance par permutation",
    family="ml",
    engine="python",
    outcome_types=["continuous", "binary", "categorical"],
    predictor_types=["continuous", "binary", "categorical"],
    min_sample_size=20,
    assumptions=list(ML_WARNINGS),
    reference_impl="scikit-learn permutation_importance",
    r_reference=None,
    phase=25,
    extra=None,
    default_params={"n_repeats": 10},
)


def compute_permutation_importance(
    df: pd.DataFrame,
    target: str,
    predictors: list[str],
    model_id: str,
    task: str,
    params: dict[str, Any] | None = None,
    random_state: int = 0,
    n_repeats: int = 10,
) -> AnalysisResult:
    """Importance par permutation sur un holdout test."""
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import train_test_split

    clean, X, y, task_norm = _prepare(df, target, predictors, task)
    if not isinstance(n_repeats, int) or n_repeats < 2:
        raise InvalidMethodInputError("n_repeats doit être un entier >= 2.")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=random_state)
    pipe = _build_pipeline(clean, predictors, model_id, task_norm, params, random_state)
    pipe.fit(X_train, y_train)
    scoring = "accuracy" if task_norm == "classification" else "r2"
    perm = permutation_importance(pipe, X_test, y_test, n_repeats=n_repeats, random_state=random_state, scoring=scoring)

    rows: list[dict[str, Any]] = []
    estimates: dict[str, float] = {}
    for name, mean, std in zip(predictors, perm.importances_mean, perm.importances_std, strict=False):
        estimates[f"importance__{name}"] = float(mean)
        rows.append({"feature": name, "importance_mean": float(mean), "importance_std": float(std)})
    rows.sort(key=lambda r: abs(float(r["importance_mean"])), reverse=True)

    return AnalysisResult(
        method="ml_permutation_importance",
        dataset_id="",
        variables={target: {"role": "target"}, **{p: {"role": "predictor"} for p in predictors}},
        sample_size=len(clean),
        preprocessing=["Prétraitement dans Pipeline sklearn (fit sur train uniquement)."],
        estimates=estimates,
        standard_errors={},
        confidence_intervals={},
        p_values={},
        model_metrics={"method_family": "ml", "model_id": model_id, "task": task_norm, "scoring": scoring, "n_repeats": n_repeats, "tables": {"importances": rows}},
        diagnostics=[],
        warnings=list(ML_WARNINGS),
        assumptions_checked=["Importance calculée sur jeu de test non vu.", "Pas d'interprétation causale."],
        generated_code="# see compute_permutation_importance",
        execution_log=["Importance par permutation calculée."],
        software_versions={"scikit-learn": "installed", "pandas": pd.__version__},
    )


PDP_SPEC = MethodSpec(
    method_id="ml_partial_dependence",
    label_fr="Dépendance partielle (PDP)",
    family="ml",
    engine="python",
    outcome_types=["continuous", "binary", "categorical"],
    predictor_types=["continuous", "binary", "categorical"],
    min_sample_size=20,
    assumptions=list(ML_WARNINGS),
    reference_impl="scikit-learn partial_dependence",
    r_reference=None,
    phase=25,
    extra=None,
    default_params={"grid_resolution": 50},
)


def compute_partial_dependence(
    df: pd.DataFrame,
    target: str,
    predictors: list[str],
    model_id: str,
    task: str,
    feature: str,
    params: dict[str, Any] | None = None,
    random_state: int = 0,
    grid_resolution: int = 50,
) -> AnalysisResult:
    """Calcule une dépendance partielle (PDP) pour une feature."""
    from sklearn.inspection import partial_dependence
    from sklearn.model_selection import train_test_split

    clean, X, y, task_norm = _prepare(df, target, predictors, task)
    if feature not in predictors:
        raise InvalidMethodInputError(f"feature '{feature}' doit faire partie des prédicteurs.")
    if not isinstance(grid_resolution, int) or grid_resolution < 5:
        raise InvalidMethodInputError("grid_resolution doit être un entier >= 5.")

    X_train, X_test, y_train, _y_test = train_test_split(X, y, test_size=0.2, random_state=random_state)
    pipe = _build_pipeline(clean, predictors, model_id, task_norm, params, random_state)
    pipe.fit(X_train, y_train)

    pd_result = partial_dependence(pipe, X_test, features=[feature], kind="average", grid_resolution=grid_resolution)
    grid_values = np.asarray(pd_result["grid_values"][0]).tolist()
    avg = np.asarray(pd_result["average"])
    # average shape: (n_targets, n_points) or (n_points,)
    if avg.ndim == 2:
        avg_values = avg[0].tolist()
    else:
        avg_values = avg.tolist()

    rows: list[dict[str, Any]] = [{"feature_value": float(v), "partial_dependence": float(a)} for v, a in zip(grid_values, avg_values, strict=False)]
    return AnalysisResult(
        method="ml_partial_dependence",
        dataset_id="",
        variables={target: {"role": "target"}, feature: {"role": "feature"}, **{p: {"role": "predictor"} for p in predictors}},
        sample_size=len(clean),
        preprocessing=["Prétraitement dans Pipeline sklearn (fit sur train uniquement)."],
        estimates={"feature": feature, "grid_size": len(rows)},
        standard_errors={},
        confidence_intervals={},
        p_values={},
        model_metrics={"method_family": "ml", "model_id": model_id, "task": task_norm, "feature": feature, "grid_resolution": grid_resolution, "tables": {"pdp": rows}},
        diagnostics=[],
        warnings=list(ML_WARNINGS),
        assumptions_checked=["PDP calculée sur jeu de test non vu.", "Pas d'interprétation causale."],
        generated_code="# see compute_partial_dependence",
        execution_log=["PDP calculée."],
        software_versions={"scikit-learn": "installed", "pandas": pd.__version__},
    )


SHAP_SPEC = MethodSpec(
    method_id="ml_shap",
    label_fr="Valeurs SHAP",
    family="ml",
    engine="python",
    outcome_types=["continuous", "binary", "categorical"],
    predictor_types=["continuous", "binary", "categorical"],
    min_sample_size=20,
    assumptions=list(ML_WARNINGS),
    reference_impl="shap",
    r_reference=None,
    phase=25,
    extra="ml",
    default_params={"max_rows": 1000},
)


def compute_shap_values(
    df: pd.DataFrame,
    target: str,
    predictors: list[str],
    model_id: str,
    task: str,
    params: dict[str, Any] | None = None,
    random_state: int = 0,
    max_rows: int = 1000,
) -> AnalysisResult:
    """Calcule des valeurs SHAP (arbres par défaut), avec échantillonnage obligatoire."""
    try:
        import shap
    except ImportError as exc:
        raise DependencyMissingError(
            "shap est requis pour l'interprétabilité SHAP. Installez-le avec : uv add --optional ml shap"
        ) from exc

    clean, X, y, task_norm = _prepare(df, target, predictors, task)
    if not isinstance(max_rows, int) or max_rows < 10:
        raise InvalidMethodInputError("max_rows doit être un entier >= 10.")
    if model_id not in TREE_MODELS:
        raise InvalidMethodInputError(
            f"SHAP par défaut supporté uniquement pour les modèles d'arbres ({sorted(TREE_MODELS)})."
        )

    if len(clean) > max_rows:
        clean = clean.sample(n=max_rows, random_state=random_state)
        X = clean[predictors]
        y = clean[target]

    pipe = _build_pipeline(clean, predictors, model_id, task_norm, params, random_state)
    pipe.fit(X, y)
    pre = pipe.named_steps["preprocess"]
    model = pipe.named_steps["model"]
    Xt = pre.transform(X)
    feature_names = list(pre.get_feature_names_out())

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(Xt)
    values = np.asarray(shap_values)
    # normalize shapes
    if values.ndim == 3:
        # (n, features, classes) or (classes, n, features)
        if values.shape[0] == len(X):
            values = values[:, :, -1]
        else:
            values = values[-1]
    mean_abs = np.mean(np.abs(values), axis=0)
    rows_shap: list[dict[str, Any]] = []
    estimates: dict[str, float] = {}
    for name, val in zip(feature_names, mean_abs, strict=False):
        estimates[f"mean_abs_shap__{name}"] = float(val)
        rows_shap.append({"feature": name, "mean_abs_shap": float(val)})
    rows_shap.sort(key=lambda r: float(r["mean_abs_shap"]), reverse=True)

    return AnalysisResult(
        method="ml_shap",
        dataset_id="",
        variables={target: {"role": "target"}, **{p: {"role": "predictor"} for p in predictors}},
        sample_size=len(clean),
        preprocessing=["Prétraitement dans Pipeline sklearn.", f"Échantillonnage SHAP max_rows={max_rows}."],
        estimates=estimates,
        standard_errors={},
        confidence_intervals={},
        p_values={},
        model_metrics={"method_family": "ml", "model_id": model_id, "task": task_norm, "max_rows": max_rows, "tables": {"shap_importance": rows_shap}},
        diagnostics=[],
        warnings=list(ML_WARNINGS),
        assumptions_checked=["Explication locale/globale approximative SHAP.", "Pas d'interprétation causale."],
        generated_code="# see compute_shap_values",
        execution_log=["Valeurs SHAP calculées (TreeExplainer)."],
        software_versions={"scikit-learn": "installed", "pandas": pd.__version__},
    )


register_method(PERM_SPEC, compute_permutation_importance)
register_method(PDP_SPEC, compute_partial_dependence)
register_method(SHAP_SPEC, compute_shap_values)
register_codegen(PERM_SPEC.method_id, lambda params: "# see compute_permutation_importance")
register_codegen(PDP_SPEC.method_id, lambda params: "# see compute_partial_dependence")
register_codegen(SHAP_SPEC.method_id, lambda params: "# see compute_shap_values")
