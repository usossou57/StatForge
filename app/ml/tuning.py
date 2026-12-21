"""Recherche d'hyperparamètres budgétée (Phase 25 T25.4)."""

from __future__ import annotations

import signal
from typing import Any

import pandas as pd

from app.errors import InvalidMethodInputError
from app.ml.models import ML_WARNINGS, get_model
from app.ml.pipeline import build_preprocessor
from app.results.codegen import register_codegen
from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, register_method

# Grilles prédéfinies par modèle (jamais générées par LLM).
PARAM_GRIDS: dict[str, dict[str, list[Any]]] = {
    "logistic": {"C": [0.01, 0.1, 1.0, 10.0], "solver": ["lbfgs", "liblinear"]},
    "linear": {"fit_intercept": [True, False]},
    "decision_tree": {"max_depth": [2, 3, 5, 10, None], "min_samples_split": [2, 5, 10], "min_samples_leaf": [1, 2, 4]},
    "random_forest": {"n_estimators": [50, 100, 200], "max_depth": [None, 5, 10], "min_samples_split": [2, 5]},
    "gradient_boosting": {"max_depth": [None, 3, 5], "learning_rate": [0.01, 0.05, 0.1], "max_iter": [100, 200]},
    "svm": {"C": [0.1, 1.0, 10.0], "kernel": ["rbf", "linear"]},
    "knn": {"n_neighbors": [3, 5, 7, 11], "weights": ["uniform", "distance"]},
    "naive_bayes": {"var_smoothing": [1e-9, 1e-8, 1e-7]},
    "mlp_small": {"hidden_layer_sizes": [(16,), (32,), (32, 16)], "alpha": [0.0001, 0.001, 0.01], "learning_rate_init": [0.001, 0.01]},
}

TUNING_SPEC = MethodSpec(
    method_id="ml_tuning",
    label_fr="Recherche d'hyperparamètres ML",
    family="ml",
    engine="python",
    outcome_types=["continuous", "binary", "categorical"],
    predictor_types=["continuous", "binary", "categorical"],
    min_sample_size=20,
    assumptions=list(ML_WARNINGS),
    reference_impl="scikit-learn RandomizedSearchCV",
    r_reference=None,
    phase=25,
    extra=None,
    default_params={"n_iter": 20, "cv": 5, "random_state": 0},
)


class _Timeout(Exception):
    pass


def _alarm_handler(signum: int, frame: Any) -> None:
    raise _Timeout("Budget temps dépassé pour la recherche d'hyperparamètres.")


def tune_hyperparameters(
    df: pd.DataFrame,
    target: str,
    predictors: list[str],
    model_id: str,
    task: str,
    n_iter: int = 20,
    cv: int = 5,
    random_state: int = 0,
    timeout: int | None = 60,
) -> AnalysisResult:
    """Recherche d'hyperparamètres avec RandomizedSearchCV et budget temps."""
    from sklearn.model_selection import KFold, RandomizedSearchCV, StratifiedKFold
    from sklearn.pipeline import Pipeline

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
    if not isinstance(n_iter, int) or n_iter < 1:
        raise InvalidMethodInputError("Le paramètre 'n_iter' doit être un entier >= 1.")
    if not isinstance(cv, int) or cv < 2:
        raise InvalidMethodInputError("Le paramètre 'cv' doit être un entier >= 2.")
    if timeout is not None and (not isinstance(timeout, int) or timeout <= 0):
        raise InvalidMethodInputError("Le paramètre 'timeout' doit être un entier > 0 ou None.")

    task_norm = task.strip().lower()
    if task_norm not in {"classification", "regression"}:
        raise InvalidMethodInputError("task doit être 'classification' ou 'regression'.")

    clean = df[[target, *predictors]].dropna(subset=[target]).copy()
    if len(clean) < cv:
        raise InvalidMethodInputError("Pas assez d'observations pour la validation croisée.")
    y = clean[target]
    X = clean[predictors]

    if task_norm == "classification" and y.nunique() < 2:
        raise InvalidMethodInputError("La cible de classification doit contenir au moins 2 classes.")

    grid = PARAM_GRIDS.get(model_id)
    if grid is None:
        raise InvalidMethodInputError(f"Pas de grille d'hyperparamètres prédéfinie pour '{model_id}'.")

    # base model/preprocessor
    from app.data.models import DataDictionary, Variable

    variables = {}
    for col in predictors:
        series = X[col]
        dtype = "numeric" if pd.api.types.is_numeric_dtype(series) else "categorical"
        variables[col] = Variable(name=col, dtype=dtype)
    dd = DataDictionary(dataset_name="inferred", n_rows=len(clean), n_columns=len(clean.columns), variables=variables, source_path="", file_hash="")

    preprocessor = build_preprocessor(dd, predictors)
    model = get_model(model_id=model_id, task=task_norm, params=None, random_state=random_state)
    pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", model)])

    param_distributions = {f"model__{k}": v for k, v in grid.items()}

    splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state) if task_norm == "classification" else KFold(n_splits=cv, shuffle=True, random_state=random_state)
    scoring = "accuracy" if task_norm == "classification" else "r2"

    search = RandomizedSearchCV(
        pipe,
        param_distributions=param_distributions,
        n_iter=n_iter,
        cv=splitter,
        scoring=scoring,
        random_state=random_state,
        refit=True,
        error_score="raise",
    )

    old_handler = signal.getsignal(signal.SIGALRM)
    timed_out = False
    try:
        if timeout is not None and hasattr(signal, "SIGALRM"):
            signal.signal(signal.SIGALRM, _alarm_handler)
            signal.alarm(timeout)
        search.fit(X, y)
    except _Timeout as exc:
        timed_out = True
        raise InvalidMethodInputError(str(exc)) from exc
    finally:
        if timeout is not None and hasattr(signal, "SIGALRM"):
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)

    best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    best_score = float(search.best_score_)

    return AnalysisResult(
        method="ml_tuning",
        dataset_id="",
        variables={target: {"role": "target"}, **{p: {"role": "predictor"} for p in predictors}},
        sample_size=len(clean),
        preprocessing=["Prétraitement dans Pipeline sklearn (imputation/encodage/standardisation appris sur train uniquement)."],
        estimates={"best_cv_score": best_score},
        standard_errors={},
        confidence_intervals={},
        p_values={},
        model_metrics={
            "method_family": "ml",
            "model_id": model_id,
            "task": task_norm,
            "cv": cv,
            "n_iter": n_iter,
            "random_state": random_state,
            "scoring": scoring,
            "best_params": best_params,
            "timeout_seconds": timeout,
            "timed_out": timed_out,
        },
        diagnostics=[],
        warnings=list(ML_WARNINGS),
        assumptions_checked=["Recherche d'hyperparamètres sur CV ; pas d'interprétation causale."],
        generated_code=_generate_tuning_code({"target": target, "predictors": predictors, "model_id": model_id, "task": task_norm, "n_iter": n_iter, "cv": cv, "random_state": random_state, "timeout": timeout}),
        execution_log=[f"RandomizedSearchCV exécuté pour {model_id} (n_iter={n_iter}, cv={cv})."],
        software_versions={"scikit-learn": "installed", "pandas": pd.__version__},
    )


def _generate_tuning_code(params: dict[str, Any]) -> str:
    return f'''# Recherche d'hyperparamètres ML (Phase 25)
import pandas as pd
from app.ml.tuning import tune_hyperparameters

df = pd.read_csv("donnees.csv")
result = tune_hyperparameters(
    df,
    target={params.get("target")!r},
    predictors={params.get("predictors")!r},
    model_id={params.get("model_id")!r},
    task={params.get("task")!r},
    n_iter={params.get("n_iter", 20)!r},
    cv={params.get("cv", 5)!r},
    random_state={params.get("random_state", 0)!r},
    timeout={params.get("timeout", 60)!r},
)
print(result.model_metrics["best_params"])
'''


register_method(TUNING_SPEC, tune_hyperparameters)
register_codegen(TUNING_SPEC.method_id, _generate_tuning_code)
