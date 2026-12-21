"""Catalogue de modèles ML supervisés (Phase 25).

Le catalogue est une liste blanche : aucun model_id hors catalogue n'est accepté.
"""

from __future__ import annotations

from typing import Any

from app.errors import InvalidMethodInputError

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
