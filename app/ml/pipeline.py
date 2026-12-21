"""Pipeline ML générique (Phase 25 T25.1).

Toutes les transformations apprises (imputation, standardisation, encodage)
sont intégrées dans un pipeline sklearn afin d'éviter les fuites de données.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.data.models import DataDictionary
from app.diagnostics.models import DiagnosticFinding, Severity
from app.errors import InvalidMethodInputError
from app.ml.models import get_model
from app.results.models import AnalysisResult

ML_WARNINGS = [
    "Un modèle prédictif ne permet pas de conclure à une relation causale.",
]


def _validate_df(df: pd.DataFrame) -> None:
    if not isinstance(df, pd.DataFrame):
        raise InvalidMethodInputError("Le paramètre 'df' doit être un pandas DataFrame.")


def _validate_column(df: pd.DataFrame, col: str, role: str) -> None:
    if not isinstance(col, str) or not col:
        raise InvalidMethodInputError(f"Le paramètre '{role}' doit être une chaîne non vide.")
    if col not in df.columns:
        raise InvalidMethodInputError(f"Colonne {role} '{col}' absente des données.")


def split_data(
    df: pd.DataFrame,
    target: str,
    test_size: float = 0.2,
    stratify: bool = True,
    random_state: int = 0,
) -> dict[str, Any]:
    """Sépare les données en jeux d'entraînement et de test.

    Args:
        df: Données source.
        target: Nom de la colonne cible.
        test_size: Proportion du jeu de test (0 < test_size < 1).
        stratify: Si True, stratification sur la cible quand applicable.
        random_state: Graine de reproductibilité.

    Returns:
        Dictionnaire contenant X_train, X_test, y_train, y_test et les index.
    """
    from sklearn.model_selection import train_test_split

    _validate_df(df)
    _validate_column(df, target, "target")
    if not isinstance(test_size, (int, float)) or not (0 < float(test_size) < 1):
        raise InvalidMethodInputError("Le paramètre 'test_size' doit être dans (0, 1).")
    if not isinstance(random_state, int) or random_state < 0:
        raise InvalidMethodInputError("Le paramètre 'random_state' doit être un entier >= 0.")

    clean = df.dropna(subset=[target]).copy()
    if len(clean) < 10:
        raise InvalidMethodInputError("Pas assez d'observations non manquantes pour la cible (minimum 10).")

    y = clean[target]
    X = clean.drop(columns=[target])

    stratify_labels = None
    # Stratify only when target is categorical/discrete with enough samples per class.
    if stratify and (not pd.api.types.is_numeric_dtype(y) or y.nunique() <= 20):
        counts = y.value_counts(dropna=True)
        if (counts >= 2).all() and y.nunique() >= 2:
            stratify_labels = y

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=float(test_size),
            random_state=random_state,
            stratify=stratify_labels,
        )
    except ValueError as exc:
        raise InvalidMethodInputError(f"Impossible de séparer les données : {exc}") from exc

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "train_index": X_train.index.tolist(),
        "test_index": X_test.index.tolist(),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "stratified": stratify_labels is not None,
    }


def _infer_kind(data_dictionary: DataDictionary, column: str, series: pd.Series | None = None) -> str:
    """Détermine si une colonne est numérique ou catégorielle."""
    var = data_dictionary.variables.get(column)
    if var is not None:
        if var.dtype in {"numeric"} or var.semantic_type in {"continuous", "count"}:
            return "numeric"
        if var.dtype in {"categorical", "text", "datetime"} or var.semantic_type in {"binary", "ordinal"}:
            return "categorical"
    if series is not None:
        if pd.api.types.is_numeric_dtype(series):
            # Heuristic: low-cardinality numeric may be categorical, but keep numeric by default.
            return "numeric"
        return "categorical"
    return "numeric"


def build_preprocessor(data_dictionary: DataDictionary, predictors: list[str]) -> Any:
    """Construit un ColumnTransformer sklearn pour les prédicteurs.

    Les transformations (imputation, encodage, standardisation) sont contenues
    dans le préprocesseur afin d'être apprises uniquement sur le train.

    Args:
        data_dictionary: Dictionnaire de données du dataset.
        predictors: Colonnes prédictrices à inclure.

    Returns:
        sklearn.compose.ColumnTransformer.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    if not isinstance(data_dictionary, DataDictionary):
        raise InvalidMethodInputError("Le paramètre 'data_dictionary' doit être un DataDictionary.")
    if not isinstance(predictors, list) or not predictors:
        raise InvalidMethodInputError("Le paramètre 'predictors' doit contenir au moins une colonne.")
    for col in predictors:
        if not isinstance(col, str) or not col:
            raise InvalidMethodInputError("Chaque prédicteur doit être une chaîne non vide.")

    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    for col in predictors:
        kind = _infer_kind(data_dictionary, col)
        if kind == "numeric":
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)

    transformers = []
    if numeric_cols:
        transformers.append(
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_cols,
            )
        )
    if categorical_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_cols,
            )
        )

    if not transformers:
        raise InvalidMethodInputError("Aucun prédicteur valide fourni au préprocesseur.")

    return ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=False)


def _scoring_for_task(task: str) -> dict[str, str]:
    task_norm = task.strip().lower()
    if task_norm == "classification":
        return {
            "accuracy": "accuracy",
            "f1_weighted": "f1_weighted",
            "precision_weighted": "precision_weighted",
            "recall_weighted": "recall_weighted",
        }
    if task_norm == "regression":
        return {
            "r2": "r2",
            "neg_mae": "neg_mean_absolute_error",
            "neg_rmse": "neg_root_mean_squared_error",
        }
    raise InvalidMethodInputError("task doit être 'classification' ou 'regression'.")


def cross_validate_model(
    df: pd.DataFrame,
    target: str,
    predictors: list[str],
    model_id: str,
    task: str,
    cv: int = 5,
    random_state: int = 0,
    data_dictionary: DataDictionary | None = None,
    params: dict[str, Any] | None = None,
) -> AnalysisResult:
    """Évalue un modèle par validation croisée sans fuite de données.

    Le prétraitement est inclus dans un Pipeline sklearn, donc appris uniquement
    sur les plis d'entraînement.

    Args:
        df: Données.
        target: Colonne cible.
        predictors: Colonnes prédictrices.
        model_id: Identifiant du modèle (catalogue blanc).
        task: "classification" ou "regression".
        cv: Nombre de plis.
        random_state: Graine.
        data_dictionary: Dictionnaire de données (optionnel). Si absent, inférence
            simple depuis les dtypes pandas.
        params: Hyperparamètres du modèle.

    Returns:
        AnalysisResult avec métriques CV.
    """
    from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
    from sklearn.pipeline import Pipeline

    _validate_df(df)
    _validate_column(df, target, "target")
    if not isinstance(predictors, list) or not predictors:
        raise InvalidMethodInputError("Le paramètre 'predictors' doit contenir au moins une colonne.")
    for col in predictors:
        _validate_column(df, col, "predictor")
    if target in predictors:
        raise InvalidMethodInputError("La cible ne doit pas figurer dans les prédicteurs.")
    if not isinstance(cv, int) or cv < 2:
        raise InvalidMethodInputError("Le paramètre 'cv' doit être un entier >= 2.")
    if not isinstance(random_state, int) or random_state < 0:
        raise InvalidMethodInputError("Le paramètre 'random_state' doit être un entier >= 0.")

    task_norm = task.strip().lower()
    scoring = _scoring_for_task(task_norm)

    cols = [target, *predictors]
    clean = df[cols].copy()
    clean = clean.dropna(subset=[target])
    if len(clean) < cv:
        raise InvalidMethodInputError(
            f"Pas assez d'observations ({len(clean)}) pour une validation croisée cv={cv}."
        )

    y = clean[target]
    X = clean[predictors]

    if task_norm == "classification":
        if y.nunique() < 2:
            raise InvalidMethodInputError("La cible de classification doit contenir au moins 2 classes.")
        min_class = int(y.value_counts().min())
        if min_class < cv:
            raise InvalidMethodInputError(
                f"La plus petite classe ({min_class}) est inférieure à cv={cv}."
            )

    # build preprocessor
    if data_dictionary is None:
        # Minimal synthetic dictionary from pandas dtypes
        from app.data.models import Variable

        variables = {}
        for col in predictors:
            series = X[col]
            dtype = "numeric" if pd.api.types.is_numeric_dtype(series) else "categorical"
            variables[col] = Variable(name=col, dtype=dtype)
        data_dictionary = DataDictionary(
            dataset_name="inferred",
            n_rows=len(clean),
            n_columns=len(cols),
            variables=variables,
            source_path="",
            file_hash="",
        )

    preprocessor = build_preprocessor(data_dictionary, predictors)
    model = get_model(model_id=model_id, task=task_norm, params=params, random_state=random_state)
    pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", model)])

    if task_norm == "classification":
        splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    else:
        splitter = KFold(n_splits=cv, shuffle=True, random_state=random_state)

    try:
        cv_result = cross_validate(
            pipe,
            X,
            y,
            cv=splitter,
            scoring=scoring,
            return_train_score=True,
            error_score="raise",
        )
    except Exception as exc:
        raise InvalidMethodInputError(f"Échec de la validation croisée : {exc}") from exc

    estimates: dict[str, float] = {}
    for key, values in cv_result.items():
        if not key.startswith("test_") and not key.startswith("train_"):
            continue
        arr = np.asarray(values, dtype=float)
        metric_name = key.replace("test_", "cv_").replace("train_", "train_")
        # convert neg metrics
        if "neg_" in metric_name:
            arr = -arr
            metric_name = metric_name.replace("neg_", "")
        estimates[f"{metric_name}_mean"] = float(np.mean(arr))
        estimates[f"{metric_name}_std"] = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0

    diagnostics: list[DiagnosticFinding] = []
    # overfitting signal (simple)
    for metric in ["accuracy", "f1_weighted", "precision_weighted", "recall_weighted", "r2"]:
        train_key = f"train_{metric}_mean"
        cv_key = f"cv_{metric}_mean"
        if train_key in estimates and cv_key in estimates:
            gap = estimates[train_key] - estimates[cv_key]
            if gap > 0.15:
                diagnostics.append(
                    DiagnosticFinding(
                        code="OVERFITTING_SUSPECTED",
                        severity=Severity.WARNING,
                        message=(
                            f"Écart train/CV important sur {metric} ({gap:.3f} > 0.15). "
                            "Risque de surapprentissage."
                        ),
                        details={"metric": metric, "train": estimates[train_key], "cv": estimates[cv_key], "gap": gap, "threshold": 0.15},
                    )
                )

    return AnalysisResult(
        method="ml_cross_validation",
        dataset_id="",
        variables={target: {"role": "target"}, **{p: {"role": "predictor"} for p in predictors}},
        sample_size=len(clean),
        preprocessing=[
            "Prétraitement dans Pipeline sklearn (imputation/encodage/standardisation appris sur train uniquement)."
        ],
        estimates=estimates,
        standard_errors={},
        confidence_intervals={},
        p_values={},
        model_metrics={
            "method_family": "ml",
            "model_id": model_id,
            "task": task_norm,
            "cv": cv,
            "random_state": random_state,
            "n_features": len(predictors),
            "scoring": list(scoring.keys()),
            "params": params or {},
        },
        diagnostics=diagnostics,
        warnings=list(ML_WARNINGS),
        assumptions_checked=[
            "Évaluation sur données non vues via validation croisée.",
            "Pas d'interprétation causale.",
        ],
        generated_code=_generate_cv_code(target, predictors, model_id, task_norm, cv, random_state, params),
        execution_log=[f"Validation croisée {cv}-fold exécutée pour {model_id} ({task_norm})."],
        software_versions={"scikit-learn": "installed", "pandas": pd.__version__},
    )


def _generate_cv_code(
    target: str,
    predictors: list[str],
    model_id: str,
    task: str,
    cv: int,
    random_state: int,
    params: dict[str, Any] | None,
) -> str:
    return f'''# Validation croisée ML (Phase 25)
import pandas as pd
from app.ml.pipeline import cross_validate_model

df = pd.read_csv("donnees.csv")
result = cross_validate_model(
    df,
    target={target!r},
    predictors={predictors!r},
    model_id={model_id!r},
    task={task!r},
    cv={cv!r},
    random_state={random_state!r},
    params={params!r},
)
print(result.estimates)
'''
