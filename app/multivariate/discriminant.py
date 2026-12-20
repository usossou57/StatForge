"""Analyse Discriminante Linéaire (LDA) et Quadratique (QDA) V2.
Implémente : LDA, QDA avec validation croisée stratifiée.
"""
from __future__ import annotations

import logging
import platform
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler

from app.diagnostics.checks_multivariate import run_all_discriminant_diagnostics
from app.results.codegen import register_codegen
from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, register_method

logger = logging.getLogger(__name__)

# ============================================================================
# 1. LDA (Linear Discriminant Analysis)
# ============================================================================

LDA_SPEC = MethodSpec(
    method_id="lda",
    label_fr="Analyse Discriminante Linéaire (LDA)",
    family="multivariate",
    engine="python",
    outcome_types=["categorical"],
    predictor_types=["continuous"],
    min_sample_size=20,
    assumptions=[
        "Variables prédictives continues",
        "Distribution normale par classe",
        "Matrices de covariance égales entre classes (homoscédasticité)",
        "Indépendance des observations",
    ],
    reference_impl="sklearn.discriminant_analysis.LinearDiscriminantAnalysis",
    r_reference="MASS::lda",
    phase=20,
    extra="multivariate",
    default_params={"solver": "svd", "shrinkage": None, "n_components": None},
)


def _generate_lda_code(params: dict[str, Any]) -> str:
    df_var = str(params.get("df_var", "df"))
    outcome = str(params["outcome"])
    predictors = list(params["predictors"])
    solver = str(params.get("solver", "svd"))
    shrinkage = params.get("shrinkage")
    n_components = params.get("n_components")
    standardize = bool(params.get("standardize", True))
    n_comp_str = "None" if n_components is None else str(n_components)
    shrink_str = "None" if shrinkage is None else str(shrinkage)
    return f"""import pandas as pd
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import confusion_matrix, accuracy_score

# 1. Chargement
# df = pd.read_csv("donnees.csv")
df = {df_var}
outcome = "{outcome}"
predictors = {predictors!r}

# 2. Préparation
X = df[predictors].dropna()
y = df.loc[X.index, outcome]
if {standardize}:
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
else:
    X_scaled = X.values

# 3. LDA
lda = LinearDiscriminantAnalysis(
    solver="{solver}",
    shrinkage={shrink_str},
    n_components={n_comp_str},
)
lda.fit(X_scaled, y)

# 4. Prédictions et validation croisée
y_pred = lda.predict(X_scaled)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
y_cv = cross_val_predict(lda, X_scaled, y, cv=cv)

# 5. Résultats
print("Accuracy:", accuracy_score(y, y_pred))
print("CV Accuracy:", accuracy_score(y, y_cv))
print("\\nMatrice de confusion :")
print(confusion_matrix(y, y_cv))
print("\\nCoefficients discriminants :")
print(pd.DataFrame(lda.coef_, columns=predictors))
print("\\nMoyennes par classe :")
print(pd.DataFrame(lda.means_, columns=predictors))
"""


def run_lda(
    df: pd.DataFrame,
    outcome: str,
    predictors: list[str],
    solver: Literal["svd", "lsqr", "eigen"] = "svd",
    shrinkage: Literal["auto"] | float | None = None,
    n_components: int | None = None,
    standardize: bool = True,
) -> AnalysisResult:
    """
    Exécute une Analyse Discriminante Linéaire (LDA).
    
    Pour la classification et la réduction de dimension supervisée.
    Assume covariance égale entre classes.
    
    Args:
        df: DataFrame contenant les données.
        outcome: Variable cible catégorielle (classes).
        predictors: Variables prédictives continues.
        solver: Solveur ("svd", "lsqr", "eigen").
        shrinkage: Régularisation ("auto", float, ou None).
        n_components: Nombre de composantes discriminantes (None = min(n_classes-1, n_features)).
        standardize: Standardiser les prédicteurs.
    
    Returns:
        AnalysisResult avec coefficients, prédictions, matrice de confusion, CV.
    """
    execution_log: list[str] = []
    warnings: list[str] = []
    
    # 1. Validation
    if not predictors:
        raise ValueError("La liste des prédicteurs ne peut pas être vide.")
    missing_vars = [v for v in [outcome] + predictors if v not in df.columns]
    if missing_vars:
        raise ValueError(f"Variables manquantes : {missing_vars}")
    
    X_raw = df[predictors]
    y_raw = df[outcome]
    n_obs_before = len(df)
    
    # Nettoyage NA
    valid_idx = X_raw.notna().all(axis=1) & y_raw.notna()
    X = X_raw[valid_idx]
    y = y_raw[valid_idx]
    n_obs_after = len(X)
    
    if n_obs_after < LDA_SPEC.min_sample_size:
        raise ValueError(f"Observations insuffisantes : {n_obs_after} < {LDA_SPEC.min_sample_size}")
    
    preprocessing: list[str] = []
    if n_obs_before != n_obs_after:
        preprocessing.append(f"Suppression de {n_obs_before - n_obs_after} lignes avec NA.")
        execution_log.append(preprocessing[0])
    
    # Vérifier nombre de classes
    n_classes = y.nunique()
    if n_classes < 2:
        raise ValueError(f"La variable cible doit avoir au moins 2 classes. Trouvé : {n_classes}")
    execution_log.append(f"Nombre de classes : {n_classes}")
    
    # Warning pour ratio observations/features faible
    n_features = len(predictors)
    if n_obs_after < 5 * n_features:
        warnings.append(
            f"Ratio observations/features faible ({n_obs_after}/{n_features} = {n_obs_after/n_features:.1f} < 5) : "
            "risque de surajustement. Envisagez de réduire le nombre de prédicteurs ou d'augmenter l'échantillon."
        )
    
    # Standardisation
    if standardize:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        execution_log.append("Prédicteurs standardisés.")
    else:
        X_scaled = X.values
        execution_log.append("Prédicteurs non standardisés.")
    
    # 2. LDA
    lda = LinearDiscriminantAnalysis(
        solver=solver,
        shrinkage=shrinkage,
        n_components=n_components,
    )
    lda.fit(X_scaled, y)
    
    # 3. Prédictions
    y_pred = lda.predict(X_scaled)
    y_proba = lda.predict_proba(X_scaled)
    
    # 4. Validation croisée stratifiée
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_cv = cross_val_predict(lda, X_scaled, y, cv=cv)
    
    # 5. Métriques
    accuracy = accuracy_score(y, y_pred)
    cv_accuracy = accuracy_score(y, y_cv)
    execution_log.append(f"Accuracy (entraînement) : {accuracy:.4f}")
    execution_log.append(f"CV Accuracy (5-fold stratifié) : {cv_accuracy:.4f}")
    
    # Matrice de confusion
    cm = confusion_matrix(y, y_cv, labels=sorted(y.unique()))
    cm_df = pd.DataFrame(
        cm,
        index=[f"True_{c}" for c in sorted(y.unique())],
        columns=[f"Pred_{c}" for c in sorted(y.unique())],
    )
    
    # 6. Composantes discriminantes
    n_discriminant = min(n_classes - 1, len(predictors))
    if n_components is not None:
        n_discriminant = min(n_components, n_discriminant)
    
    # Coefficients et moyennes par classe
    coef_df = pd.DataFrame(
        lda.coef_,
        index=[f"LD{i+1}" for i in range(lda.coef_.shape[0])],
        columns=predictors,
    )
    means_df = pd.DataFrame(
        lda.means_,
        index=sorted(y.unique()),
        columns=predictors,
    )
    
    # 7. Scores discriminants (projection)
    if hasattr(lda, "xbar_"):
        X_centered = X_scaled - lda.xbar_
    else:
        X_centered = X_scaled - X_scaled.mean(axis=0)
    discriminant_scores = X_centered @ lda.coef_.T
    scores_df = pd.DataFrame(
        discriminant_scores,
        index=X.index,
        columns=[f"LD{i+1}" for i in range(discriminant_scores.shape[1])],
    )
    scores_df["true_class"] = y.values
    scores_df["predicted_class"] = y_pred
    
    model_metrics = {
        "method_family": LDA_SPEC.family,
        "n_obs_used": n_obs_after,
        "n_obs_dropped": n_obs_before - n_obs_after,
        "n_classes": n_classes,
        "n_discriminants": n_discriminant,
        "solver": solver,
        "shrinkage": shrinkage,
        "standardized": standardize,
        "accuracy": float(accuracy),
        "cv_accuracy": float(cv_accuracy),
        "tables": {
            "confusion_matrix": cm_df.reset_index().to_dict(orient="records"),
            "coefficients": coef_df.reset_index().to_dict(orient="records"),
            "class_means": means_df.reset_index().to_dict(orient="records"),
            "discriminant_scores": scores_df.reset_index().to_dict(orient="records"),
            "class_probabilities": pd.DataFrame(
                y_proba, index=X.index, columns=sorted(y.unique())
            ).reset_index().to_dict(orient="records"),
        }
    }
    
    generated_code = _generate_lda_code(
        {
            "outcome": outcome,
            "predictors": predictors,
            "solver": solver,
            "shrinkage": shrinkage,
            "n_components": n_components,
            "standardize": standardize,
        }
    )
    
    # Diagnostics
    diagnostics = run_all_discriminant_diagnostics(
        n_classes=n_classes,
        n_features=len(predictors),
        n_obs=n_obs_after,
        cv_accuracy=cv_accuracy,
    )
    
    return AnalysisResult(
        method=LDA_SPEC.method_id,
        dataset_id="",
        variables={outcome: {"role": "outcome"}, **{p: {"role": "predictor"} for p in predictors}},
        sample_size=n_obs_after,
        preprocessing=preprocessing,
        estimates={},
        standard_errors={},
        confidence_intervals={},
        p_values={},
        model_metrics=model_metrics,
        diagnostics=diagnostics,
        warnings=warnings + [
            "LDA assume covariance égale entre classes. "
            "Vérifier avec QDA si cette hypothèse est violée."
        ],
        assumptions_checked=LDA_SPEC.assumptions,
        generated_code=generated_code,
        execution_log=execution_log,
        software_versions={"sklearn": "installed"},
    )


# ============================================================================
# 2. QDA (Quadratic Discriminant Analysis)
# ============================================================================

QDA_SPEC = MethodSpec(
    method_id="qda",
    label_fr="Analyse Discriminante Quadratique (QDA)",
    family="multivariate",
    engine="python",
    outcome_types=["categorical"],
    predictor_types=["continuous"],
    min_sample_size=30,
    assumptions=[
        "Variables prédictives continues",
        "Distribution normale par classe",
        "Matrices de covariance DIFFÉRENTES entre classes",
        "Indépendance des observations",
    ],
    reference_impl="sklearn.discriminant_analysis.QuadraticDiscriminantAnalysis",
    r_reference="MASS::qda",
    phase=20,
    extra="multivariate",
    default_params={"reg_param": 0.0},
)


def _generate_qda_code(params: dict[str, Any]) -> str:
    df_var = str(params.get("df_var", "df"))
    outcome = str(params["outcome"])
    predictors = list(params["predictors"])
    reg_param = float(params.get("reg_param", 0.0))
    standardize = bool(params.get("standardize", True))
    return f"""import pandas as pd
import numpy as np
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import confusion_matrix, accuracy_score

# 1. Chargement
# df = pd.read_csv("donnees.csv")
df = {df_var}
outcome = "{outcome}"
predictors = {predictors!r}

# 2. Préparation
X = df[predictors].dropna()
y = df.loc[X.index, outcome]
if {standardize}:
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
else:
    X_scaled = X.values

# 3. QDA
qda = QuadraticDiscriminantAnalysis(reg_param={reg_param})
qda.fit(X_scaled, y)

# 4. Prédictions et validation croisée
y_pred = qda.predict(X_scaled)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
y_cv = cross_val_predict(qda, X_scaled, y, cv=cv)

# 5. Résultats
print("Accuracy:", accuracy_score(y, y_pred))
print("CV Accuracy:", accuracy_score(y, y_cv))
print("\\nMatrice de confusion :")
print(confusion_matrix(y, y_cv))
print("\\nMoyennes par classe :")
print(pd.DataFrame(qda.means_, columns=predictors))
"""


def run_qda(
    df: pd.DataFrame,
    outcome: str,
    predictors: list[str],
    reg_param: float = 0.0,
    standardize: bool = True,
) -> AnalysisResult:
    """
    Exécute une Analyse Discriminante Quadratique (QDA).
    
    Pour la classification quand les covariances diffèrent entre classes.
    Plus flexible que LDA mais nécessite plus d'observations par classe.
    
    Args:
        df: DataFrame contenant les données.
        outcome: Variable cible catégorielle.
        predictors: Variables prédictives continues.
        reg_param: Régularisation de la covariance (0 = pas de régularisation).
        standardize: Standardiser les prédicteurs.
    
    Returns:
        AnalysisResult avec prédictions, matrice de confusion, CV.
    """
    execution_log: list[str] = []
    warnings: list[str] = []
    
    if not predictors:
        raise ValueError("La liste des prédicteurs ne peut pas être vide.")
    missing_vars = [v for v in [outcome] + predictors if v not in df.columns]
    if missing_vars:
        raise ValueError(f"Variables manquantes : {missing_vars}")
    
    X_raw = df[predictors]
    y_raw = df[outcome]
    n_obs_before = len(df)
    
    valid_idx = X_raw.notna().all(axis=1) & y_raw.notna()
    X = X_raw[valid_idx]
    y = y_raw[valid_idx]
    n_obs_after = len(X)
    
    if n_obs_after < QDA_SPEC.min_sample_size:
        raise ValueError(f"Observations insuffisantes : {n_obs_after} < {QDA_SPEC.min_sample_size}")
    
    preprocessing: list[str] = []
    if n_obs_before != n_obs_after:
        preprocessing.append(f"Suppression de {n_obs_before - n_obs_after} lignes avec NA.")
        execution_log.append(preprocessing[0])
    
    n_classes = y.nunique()
    if n_classes < 2:
        raise ValueError(f"Variable cible doit avoir >= 2 classes. Trouvé : {n_classes}")
    execution_log.append(f"Nombre de classes : {n_classes}")
    
    # Vérifier taille par classe
    class_counts = y.value_counts()
    min_class = class_counts.min()
    if min_class < len(predictors) + 1:
        warnings.append(
            f"Classe la plus petite : {min_class} obs, prédicteurs : {len(predictors)}. "
            "QDA peut être instable (matrice de covariance singulière). "
            "Envisagez reg_param > 0 ou LDA."
        )
    execution_log.append(f"Min observations par classe : {min_class}")
    
    if standardize:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        execution_log.append("Prédicteurs standardisés.")
    else:
        X_scaled = X.values
        execution_log.append("Prédicteurs non standardisés.")
    
    # QDA
    qda = QuadraticDiscriminantAnalysis(reg_param=reg_param)
    qda.fit(X_scaled, y)
    
    y_pred = qda.predict(X_scaled)
    y_proba = qda.predict_proba(X_scaled)
    
    # Validation croisée
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_cv = cross_val_predict(qda, X_scaled, y, cv=cv)
    
    accuracy = accuracy_score(y, y_pred)
    cv_accuracy = accuracy_score(y, y_cv)
    execution_log.append(f"Accuracy : {accuracy:.4f}")
    execution_log.append(f"CV Accuracy : {cv_accuracy:.4f}")
    
    # Matrice de confusion
    cm = confusion_matrix(y, y_cv, labels=sorted(y.unique()))
    cm_df = pd.DataFrame(
        cm,
        index=[f"True_{c}" for c in sorted(y.unique())],
        columns=[f"Pred_{c}" for c in sorted(y.unique())],
    )
    
    # Moyennes par classe
    means_df = pd.DataFrame(
        qda.means_,
        index=sorted(y.unique()),
        columns=predictors,
    )
    
    model_metrics = {
        "method_family": QDA_SPEC.family,
        "n_obs_used": n_obs_after,
        "n_obs_dropped": n_obs_before - n_obs_after,
        "n_classes": n_classes,
        "reg_param": reg_param,
        "standardized": standardize,
        "accuracy": float(accuracy),
        "cv_accuracy": float(cv_accuracy),
        "tables": {
            "confusion_matrix": cm_df.reset_index().to_dict(orient="records"),
            "class_means": means_df.reset_index().to_dict(orient="records"),
            "class_probabilities": pd.DataFrame(
                qda.predict_proba(X_scaled), index=X.index, columns=sorted(y.unique())
            ).reset_index().to_dict(orient="records"),
        }
    }
    
    generated_code = _generate_qda_code(
        {
            "outcome": outcome,
            "predictors": predictors,
            "reg_param": reg_param,
            "standardize": standardize,
        }
    )
    
    diagnostics = run_all_discriminant_diagnostics(
        n_classes=n_classes,
        n_features=len(predictors),
        n_obs=n_obs_after,
        cv_accuracy=cv_accuracy,
    )
    
    return AnalysisResult(
        method=QDA_SPEC.method_id,
        dataset_id="",
        variables={outcome: {"role": "outcome"}, **{p: {"role": "predictor"} for p in predictors}},
        sample_size=n_obs_after,
        preprocessing=preprocessing,
        estimates={},
        standard_errors={},
        confidence_intervals={},
        p_values={},
        model_metrics=model_metrics,
        diagnostics=diagnostics,
        warnings=warnings + [
            "QDA ne suppose pas covariance égale entre classes. "
            "Plus flexible mais nécessite plus de données par classe."
        ],
        assumptions_checked=QDA_SPEC.assumptions,
        generated_code=generated_code,
        execution_log=execution_log,
        software_versions={"sklearn": "installed"},
    )


# Enregistrement dans le registre au chargement du module
register_method(LDA_SPEC, run_lda)
register_method(QDA_SPEC, run_qda)
register_codegen(LDA_SPEC.method_id, _generate_lda_code)
register_codegen(QDA_SPEC.method_id, _generate_qda_code)