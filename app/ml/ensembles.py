"""Ensembles ML (Phase 25 T25.7)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.errors import InvalidMethodInputError
from app.ml.models import ML_WARNINGS, get_model
from app.ml.pipeline import build_preprocessor
from app.results.codegen import register_codegen
from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, register_method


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


def _make_preprocessor(df: pd.DataFrame, predictors: list[str]):
    from app.data.models import DataDictionary, Variable

    variables = {}
    for col in predictors:
        series = df[col]
        dtype = "numeric" if pd.api.types.is_numeric_dtype(series) else "categorical"
        variables[col] = Variable(name=col, dtype=dtype)
    dd = DataDictionary(dataset_name="inferred", n_rows=len(df), n_columns=len(df.columns), variables=variables, source_path="", file_hash="")
    return build_preprocessor(dd, predictors)


def _score(pipe, X_test, y_test, task: str) -> dict[str, float]:
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        mean_absolute_error,
        mean_squared_error,
        r2_score,
    )

    pred = pipe.predict(X_test)
    if task == "classification":
        return {
            "accuracy": float(accuracy_score(y_test, pred)),
            "f1_weighted": float(f1_score(y_test, pred, average="weighted", zero_division=0)),
        }
    mse = float(mean_squared_error(y_test, pred))
    return {"mae": float(mean_absolute_error(y_test, pred)), "rmse": float(np.sqrt(mse)), "r2": float(r2_score(y_test, pred))}


STACKING_SPEC = MethodSpec(
    method_id="ml_stacking",
    label_fr="Stacking (ensemble)",
    family="ml",
    engine="python",
    outcome_types=["continuous", "binary", "categorical"],
    predictor_types=["continuous", "binary", "categorical"],
    min_sample_size=30,
    assumptions=list(ML_WARNINGS),
    reference_impl="scikit-learn StackingClassifier/Regressor",
    r_reference=None,
    phase=25,
    extra=None,
    default_params={"cv": 5},
)


def run_stacking(
    df: pd.DataFrame,
    target: str,
    predictors: list[str],
    base_model_ids: list[str],
    final_model_id: str = "logistic",
    task: str = "classification",
    cv: int = 5,
    random_state: int = 0,
) -> AnalysisResult:
    """Ensemble stacking (scikit-learn) évalué sur holdout test."""
    from sklearn.ensemble import StackingClassifier, StackingRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline

    clean, X, y, task_norm = _prepare(df, target, predictors, task)
    if not isinstance(base_model_ids, list) or len(base_model_ids) < 2:
        raise InvalidMethodInputError("base_model_ids doit contenir au moins 2 modèles.")
    if not isinstance(cv, int) or cv < 2:
        raise InvalidMethodInputError("cv doit être un entier >= 2.")

    estimators = []
    for model_id in base_model_ids:
        est = get_model(model_id=model_id, task=task_norm, params=None, random_state=random_state)
        estimators.append((model_id, est))

    final_estimator = get_model(model_id=final_model_id, task=task_norm, params=None, random_state=random_state)
    if task_norm == "classification":
        stack = StackingClassifier(estimators=estimators, final_estimator=final_estimator, cv=cv, passthrough=False)
    else:
        stack = StackingRegressor(estimators=estimators, final_estimator=final_estimator, cv=cv, passthrough=False)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=random_state, stratify=y if task_norm == "classification" and y.nunique() > 1 else None)
    pipe = Pipeline(steps=[("preprocess", _make_preprocessor(clean, predictors)), ("model", stack)])
    pipe.fit(X_train, y_train)
    metrics = _score(pipe, X_test, y_test, task_norm)

    return AnalysisResult(
        method="ml_stacking",
        dataset_id="",
        variables={target: {"role": "target"}, **{p: {"role": "predictor"} for p in predictors}},
        sample_size=len(clean),
        preprocessing=["Prétraitement dans Pipeline sklearn (fit sur train uniquement)."],
        estimates={f"test_{k}": v for k, v in metrics.items()},
        standard_errors={},
        confidence_intervals={},
        p_values={},
        model_metrics={"method_family": "ml", "task": task_norm, "base_model_ids": list(base_model_ids), "final_model_id": final_model_id, "cv": cv, "random_state": random_state},
        diagnostics=[],
        warnings=list(ML_WARNINGS),
        assumptions_checked=["Évaluation sur jeu de test non vu.", "Pas d'interprétation causale."],
        generated_code="# see run_stacking",
        execution_log=[f"Stacking entraîné ({base_model_ids} -> {final_model_id})."],
        software_versions={"scikit-learn": "installed", "pandas": pd.__version__},
    )


BAGGING_SPEC = MethodSpec(
    method_id="ml_bagging",
    label_fr="Bagging (ensemble)",
    family="ml",
    engine="python",
    outcome_types=["continuous", "binary", "categorical"],
    predictor_types=["continuous", "binary", "categorical"],
    min_sample_size=30,
    assumptions=list(ML_WARNINGS),
    reference_impl="scikit-learn BaggingClassifier/Regressor",
    r_reference=None,
    phase=25,
    extra=None,
    default_params={"n_estimators": 10},
)


def run_bagging(
    df: pd.DataFrame,
    target: str,
    predictors: list[str],
    model_id: str = "decision_tree",
    task: str = "classification",
    n_estimators: int = 10,
    random_state: int = 0,
) -> AnalysisResult:
    """Ensemble bagging (scikit-learn) évalué sur holdout test."""
    from sklearn.ensemble import BaggingClassifier, BaggingRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline

    clean, X, y, task_norm = _prepare(df, target, predictors, task)
    if not isinstance(n_estimators, int) or n_estimators < 2:
        raise InvalidMethodInputError("n_estimators doit être un entier >= 2.")

    base = get_model(model_id=model_id, task=task_norm, params=None, random_state=random_state)
    if task_norm == "classification":
        bag = BaggingClassifier(estimator=base, n_estimators=n_estimators, random_state=random_state)
    else:
        bag = BaggingRegressor(estimator=base, n_estimators=n_estimators, random_state=random_state)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=random_state, stratify=y if task_norm == "classification" and y.nunique() > 1 else None)
    pipe = Pipeline(steps=[("preprocess", _make_preprocessor(clean, predictors)), ("model", bag)])
    pipe.fit(X_train, y_train)
    metrics = _score(pipe, X_test, y_test, task_norm)

    return AnalysisResult(
        method="ml_bagging",
        dataset_id="",
        variables={target: {"role": "target"}, **{p: {"role": "predictor"} for p in predictors}},
        sample_size=len(clean),
        preprocessing=["Prétraitement dans Pipeline sklearn (fit sur train uniquement)."],
        estimates={f"test_{k}": v for k, v in metrics.items()},
        standard_errors={},
        confidence_intervals={},
        p_values={},
        model_metrics={"method_family": "ml", "task": task_norm, "model_id": model_id, "n_estimators": n_estimators, "random_state": random_state},
        diagnostics=[],
        warnings=list(ML_WARNINGS),
        assumptions_checked=["Évaluation sur jeu de test non vu.", "Pas d'interprétation causale."],
        generated_code="# see run_bagging",
        execution_log=[f"Bagging entraîné ({model_id}, n_estimators={n_estimators})."],
        software_versions={"scikit-learn": "installed", "pandas": pd.__version__},
    )


register_method(STACKING_SPEC, run_stacking)
register_method(BAGGING_SPEC, run_bagging)
register_codegen(STACKING_SPEC.method_id, lambda params: "# see run_stacking")
register_codegen(BAGGING_SPEC.method_id, lambda params: "# see run_bagging")
