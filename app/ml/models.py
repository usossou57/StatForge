"""Catalogue de modèles ML supervisés (Phase 25).

Le catalogue est une liste blanche : aucun model_id hors catalogue n'est accepté.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.errors import InvalidMethodInputError
from app.results.codegen import register_codegen
from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, register_method

# Grilles/hyperparamètres par défaut minimaux (T25.4 définira les grilles de recherche).
MODEL_CATALOG: dict[str, dict[str, Any]] = {
    "logistic": {
        "task": ["classification"],
        "factory": "sklearn.linear_model.LogisticRegression",
        "default_params": {"max_iter": 1000},
    },
    "linear": {
        "task": ["regression"],
        "factory": "sklearn.linear_model.LinearRegression",
        "default_params": {},
    },
    "decision_tree": {
        "task": ["classification", "regression"],
        "factory": {
            "classification": "sklearn.tree.DecisionTreeClassifier",
            "regression": "sklearn.tree.DecisionTreeRegressor",
        },
        "default_params": {},
    },
    "random_forest": {
        "task": ["classification", "regression"],
        "factory": {
            "classification": "sklearn.ensemble.RandomForestClassifier",
            "regression": "sklearn.ensemble.RandomForestRegressor",
        },
        "default_params": {"n_estimators": 100},
    },
    "gradient_boosting": {
        "task": ["classification", "regression"],
        "factory": {
            "classification": "sklearn.ensemble.HistGradientBoostingClassifier",
            "regression": "sklearn.ensemble.HistGradientBoostingRegressor",
        },
        "default_params": {},
    },
    "svm": {
        "task": ["classification", "regression"],
        "factory": {
            "classification": "sklearn.svm.SVC",
            "regression": "sklearn.svm.SVR",
        },
        "default_params": {"probability": True},
    },
    "knn": {
        "task": ["classification", "regression"],
        "factory": {
            "classification": "sklearn.neighbors.KNeighborsClassifier",
            "regression": "sklearn.neighbors.KNeighborsRegressor",
        },
        "default_params": {},
    },
    "naive_bayes": {
        "task": ["classification"],
        "factory": "sklearn.naive_bayes.GaussianNB",
        "default_params": {},
    },
    "mlp_small": {
        "task": ["classification", "regression"],
        "factory": {
            "classification": "sklearn.neural_network.MLPClassifier",
            "regression": "sklearn.neural_network.MLPRegressor",
        },
        "default_params": {"hidden_layer_sizes": (32,), "max_iter": 500},
    },
}


def _import_symbol(path: str) -> Any:
    module_name, attr = path.rsplit(".", 1)
    import importlib

    module = importlib.import_module(module_name)
    return getattr(module, attr)


def get_model(model_id: str, task: str, params: dict[str, Any] | None = None, random_state: int = 0) -> Any:
    """Instancie un modèle sklearn depuis le catalogue.

    Args:
        model_id: Identifiant dans MODEL_CATALOG.
        task: "classification" ou "regression".
        params: Hyperparamètres (fusionnés sur les défauts).
        random_state: Graine de reproductibilité.

    Returns:
        Estimateur sklearn non entraîné.

    Raises:
        InvalidMethodInputError: model_id inconnu ou tâche incompatible.
    """
    if model_id not in MODEL_CATALOG:
        raise InvalidMethodInputError(
            f"model_id '{model_id}' inconnu. Modèles disponibles : {sorted(MODEL_CATALOG)}."
        )
    spec = MODEL_CATALOG[model_id]
    task_norm = task.strip().lower()
    if task_norm not in {"classification", "regression"}:
        raise InvalidMethodInputError("task doit être 'classification' ou 'regression'.")
    if task_norm not in spec["task"]:
        raise InvalidMethodInputError(
            f"Le modèle '{model_id}' ne supporte pas la tâche '{task_norm}'."
        )

    factory = spec["factory"]
    factory_path = factory[task_norm] if isinstance(factory, dict) else factory
    cls = _import_symbol(factory_path)

    merged: dict[str, Any] = dict(spec.get("default_params", {}))
    if params:
        if not isinstance(params, dict):
            raise InvalidMethodInputError("Le paramètre 'params' doit être un dictionnaire.")
        merged.update(params)

    # random_state when supported
    import inspect

    sig = inspect.signature(cls.__init__)
    if "random_state" in sig.parameters and "random_state" not in merged:
        merged["random_state"] = random_state

    # SVM: probability True is expensive but useful for metrics; keep default but don't force for SVR
    if model_id == "svm" and task_norm == "regression":
        merged.pop("probability", None)

    return cls(**merged)

ML_WARNINGS = [
    "Un modèle prédictif ne permet pas de conclure à une relation causale.",
]

ML_MODEL_SPEC = MethodSpec(
    method_id="ml_supervised",
    label_fr="Modèle supervisé ML",
    family="ml",
    engine="python",
    outcome_types=["continuous", "binary", "categorical"],
    predictor_types=["continuous", "binary", "categorical"],
    min_sample_size=20,
    assumptions=list(ML_WARNINGS),
    reference_impl="scikit-learn",
    r_reference=None,
    phase=25,
    extra=None,
    default_params={"test_size": 0.2, "cv": 0},
)


def _make_data_dictionary(df: pd.DataFrame, predictors: list[str]) -> Any:
    from app.data.models import DataDictionary, Variable

    variables: dict[str, Variable] = {}
    for col in predictors:
        series = df[col]
        dtype = "numeric" if pd.api.types.is_numeric_dtype(series) else "categorical"
        variables[col] = Variable(name=col, dtype=dtype)
    return DataDictionary(dataset_name="inferred", n_rows=len(df), n_columns=len(df.columns), variables=variables, source_path="", file_hash="")


def _classification_metrics(y_true: pd.Series, y_pred: np.ndarray, y_proba: np.ndarray | None) -> dict[str, float]:
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    metrics: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }
    if y_proba is not None:
        try:
            from sklearn.metrics import log_loss, roc_auc_score

            labels = np.unique(y_true)
            if len(labels) == 2:
                proba_pos = y_proba[:, 1] if y_proba.ndim == 2 else y_proba
                metrics["auc_roc"] = float(roc_auc_score(y_true, proba_pos))
            else:
                metrics["auc_roc_ovr_weighted"] = float(
                    roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted")
                )
            metrics["log_loss"] = float(log_loss(y_true, y_proba, labels=labels))
        except (ValueError, TypeError):
            pass
    return metrics


def _regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    # median relative error (guard zeros)
    denom = np.where(np.abs(y_true.to_numpy(dtype=float)) < 1e-12, np.nan, np.abs(y_true.to_numpy(dtype=float)))
    rel = np.abs((y_true.to_numpy(dtype=float) - y_pred) / denom)
    mape_like = float(np.nanmedian(rel)) if np.any(np.isfinite(rel)) else float("nan")
    return {"mae": mae, "rmse": rmse, "r2": r2, "median_relative_error": mape_like}


def run_ml_model(
    df: pd.DataFrame,
    target: str,
    predictors: list[str],
    model_id: str,
    task: str,
    params: dict[str, Any] | None = None,
    random_state: int = 0,
) -> AnalysisResult:
    """Entraîne et évalue un modèle supervisé sur un split train/test.

    L'évaluation est faite sur données non vues (jeu de test). Le prétraitement
    est appris sur le train uniquement (pipeline).
    """
    from sklearn.pipeline import Pipeline

    from app.ml.pipeline import build_preprocessor, split_data

    if not isinstance(df, pd.DataFrame):
        raise InvalidMethodInputError("Le paramètre 'df' doit être un pandas DataFrame.")
    if not isinstance(target, str) or not target:
        raise InvalidMethodInputError("Le paramètre 'target' doit être une chaîne non vide.")
    if target not in df.columns:
        raise InvalidMethodInputError(f"Colonne target '{target}' absente des données.")
    if not isinstance(predictors, list) or not predictors:
        raise InvalidMethodInputError("Le paramètre 'predictors' doit contenir au moins une colonne.")
    for col in predictors:
        if col not in df.columns:
            raise InvalidMethodInputError(f"Colonne predictor '{col}' absente des données.")
    if target in predictors:
        raise InvalidMethodInputError("La cible ne doit pas figurer dans les prédicteurs.")
    if not isinstance(random_state, int) or random_state < 0:
        raise InvalidMethodInputError("Le paramètre 'random_state' doit être un entier >= 0.")

    task_norm = task.strip().lower()
    if task_norm not in {"classification", "regression"}:
        raise InvalidMethodInputError("task doit être 'classification' ou 'regression'.")

    clean = df[[target, *predictors]].dropna(subset=[target]).copy()
    if len(clean) < 20:
        raise InvalidMethodInputError("Pas assez d'observations complètes (minimum 20).")

    split = split_data(clean, target=target, test_size=0.2, stratify=(task_norm == "classification"), random_state=random_state)
    X_train, X_test = split["X_train"][predictors], split["X_test"][predictors]
    y_train, y_test = split["y_train"], split["y_test"]

    data_dictionary = _make_data_dictionary(clean, predictors)
    preprocessor = build_preprocessor(data_dictionary, predictors)
    model = get_model(model_id=model_id, task=task_norm, params=params, random_state=random_state)
    pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", model)])

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    y_proba = None
    if task_norm == "classification" and hasattr(pipe, "predict_proba"):
        try:
            y_proba = pipe.predict_proba(X_test)
        except (AttributeError, NotImplementedError, ValueError):
            y_proba = None

    if task_norm == "classification":
        test_metrics = _classification_metrics(y_test, y_pred, y_proba)
    else:
        test_metrics = _regression_metrics(y_test, y_pred)

    # train metrics for overfitting signal
    y_pred_train = pipe.predict(X_train)
    if task_norm == "classification":
        y_proba_train = None
        if hasattr(pipe, "predict_proba"):
            try:
                y_proba_train = pipe.predict_proba(X_train)
            except (AttributeError, NotImplementedError, ValueError):
                y_proba_train = None
        train_metrics = _classification_metrics(y_train, y_pred_train, y_proba_train)
    else:
        train_metrics = _regression_metrics(y_train, y_pred_train)

    estimates = {f"test_{k}": v for k, v in test_metrics.items()}
    estimates.update({f"train_{k}": v for k, v in train_metrics.items()})

    diagnostics = []
    # overfitting check
    key = "accuracy" if task_norm == "classification" else "r2"
    if key in test_metrics and key in train_metrics:
        gap = float(train_metrics[key] - test_metrics[key])
        if gap > 0.15:
            from app.diagnostics.models import DiagnosticFinding, Severity

            diagnostics.append(
                DiagnosticFinding(
                    code="OVERFITTING_SUSPECTED",
                    severity=Severity.WARNING,
                    message=f"Écart train/test important sur {key} ({gap:.3f} > 0.15). Risque de surapprentissage.",
                    details={"metric": key, "train": train_metrics[key], "test": test_metrics[key], "gap": gap, "threshold": 0.15},
                )
            )

    return AnalysisResult(
        method="ml_supervised",
        dataset_id="",
        variables={target: {"role": "target"}, **{p: {"role": "predictor"} for p in predictors}},
        sample_size=len(clean),
        preprocessing=["Prétraitement dans Pipeline sklearn (imputation/encodage/standardisation appris sur train uniquement)."],
        estimates=estimates,
        standard_errors={},
        confidence_intervals={},
        p_values={},
        model_metrics={
            "method_family": "ml",
            "model_id": model_id,
            "task": task_norm,
            "random_state": random_state,
            "n_features": len(predictors),
            "n_train": split["n_train"],
            "n_test": split["n_test"],
            "params": params or {},
        },
        diagnostics=diagnostics,
        warnings=list(ML_WARNINGS),
        assumptions_checked=["Évaluation sur jeu de test non vu.", "Pas d'interprétation causale."],
        generated_code=_generate_ml_code({"target": target, "predictors": predictors, "model_id": model_id, "task": task_norm, "params": params, "random_state": random_state}),
        execution_log=[f"Modèle {model_id} ({task_norm}) entraîné puis évalué sur jeu de test."],
        software_versions={"scikit-learn": "installed", "pandas": pd.__version__},
    )


def _generate_ml_code(params: dict[str, Any]) -> str:
    return f'''# Modèle supervisé ML (Phase 25)
import pandas as pd
from app.ml.models import run_ml_model

df = pd.read_csv("donnees.csv")
result = run_ml_model(
    df,
    target={params.get("target")!r},
    predictors={params.get("predictors")!r},
    model_id={params.get("model_id")!r},
    task={params.get("task")!r},
    params={params.get("params")!r},
    random_state={params.get("random_state", 0)!r},
)
print(result.estimates)
'''


register_method(ML_MODEL_SPEC, run_ml_model)
register_codegen(ML_MODEL_SPEC.method_id, _generate_ml_code)
