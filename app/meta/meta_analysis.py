"""Méta-analyse (Phase 23 T23.6).

Implémente une méta-analyse à effets fixes ou aléatoires :

- effet fixe et DerSimonian-Laird : calcul Python natif via
  ``statsmodels.stats.meta_analysis.combine_effects`` ;
- REML et autres estimateurs à effets aléatoires : calcul via R
  ``metafor::rma``.

Résultats retournés : effet combiné, intervalle de confiance, p-valeur,
hétérogénéité Q, I², τ². Un diagnostic ``HIGH_HETEROGENEITY`` est émis si
I² > 75 % (seuil fixé par la spécification V2, T23.6 ; règle usuelle issue
de Higgins & Thompson, 2002, BMJ / Cochrane Handbook : I² > 75 % = hétérogénéité
considérable).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from app.diagnostics.models import DiagnosticFinding, Severity
from app.errors import (
    DependencyMissingError,
    InvalidMethodInputError,
    StatisticalIDEError,
)
from app.r_bridge.bridge import call_r_script_with_data
from app.results.codegen import register_codegen
from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, register_method

HIGH_HETEROGENEITY_THRESHOLD = 75.0
_HIGH_HETEROGENEITY_SOURCE = (
    "Spécification V2, T23.6 ; seuil usuel I² > 75 % (Higgins & Thompson, 2002 ; "
    "Cochrane Handbook, hétérogénéité considérable)."
)

META_ANALYSIS_SPEC = MethodSpec(
    method_id="meta_analysis",
    label_fr="Méta-analyse (effets fixe/aléatoire)",
    family="meta",
    engine="python",
    outcome_types=["continuous"],
    predictor_types=[],
    min_sample_size=2,
    assumptions=[
        "Indépendance des études incluses",
        "Tailles d'effet et variances correctement rapportées",
        "Homogénéité conceptuelle des études (pertinence de la synthèse)",
        "Modèle à effets aléatoires : distribution normale des vrais effets",
    ],
    reference_impl="statsmodels.stats.meta_analysis / metafor::rma",
    r_reference="metafor::rma",
    phase=23,
    extra=None,
    default_params={"model": "random", "method": "REML"},
)


def _ensure_column(df: pd.DataFrame, column: str, role: str) -> None:
    if not isinstance(column, str) or not column:
        raise InvalidMethodInputError(f"Le paramètre '{role}' doit être une chaîne non vide.")
    if column not in df.columns:
        raise InvalidMethodInputError(f"Colonne {role} '{column}' absente des données.")


def _normalize_model(model: Any) -> str:
    if not isinstance(model, str) or not model.strip():
        raise InvalidMethodInputError("Le paramètre 'model' doit être 'fixed' ou 'random'.")
    normalized = model.strip().lower()
    aliases = {
        "fixed": "fixed",
        "fe": "fixed",
        "common": "fixed",
        "random": "random",
        "re": "random",
    }
    resolved = aliases.get(normalized)
    if resolved is None:
        raise InvalidMethodInputError(
            f"Modèle de méta-analyse non supporté : '{model}'. Choisir : fixed ou random."
        )
    return resolved


def _normalize_method(method: Any, model: str) -> str:
    if not isinstance(method, str) or not method.strip():
        raise InvalidMethodInputError("Le paramètre 'method' doit être une chaîne non vide.")
    normalized = method.strip().upper()
    if model == "fixed":
        return "FE"
    allowed = {"REML", "DL", "PM", "ML", "EB", "HS", "SJ", "HE", "GENQ"}
    if normalized not in allowed:
        raise InvalidMethodInputError(
            f"Méthode d'estimation non supportée : '{method}'. Choisir parmi : "
            f"{', '.join(sorted(allowed))}."
        )
    return normalized


def _finite_float_array(series: pd.Series, name: str) -> np.ndarray:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    if np.any(~np.isfinite(values)):
        raise InvalidMethodInputError(
            f"La colonne '{name}' contient des valeurs non numériques ou non finies."
        )
    return values


def _prepare_meta_data(
    df: pd.DataFrame,
    effect: str,
    variance: str | None,
    se: str | None,
    study_labels: str,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list[str], list[str], list[str]]:
    if not isinstance(df, pd.DataFrame):
        raise InvalidMethodInputError("Le paramètre 'df' doit être un pandas DataFrame.")
    for role, col in [("effect", effect), ("study_labels", study_labels)]:
        _ensure_column(df, col, role)

    if (variance is None or (isinstance(variance, str) and not variance)) and (
        se is None or (isinstance(se, str) and not se)
    ):
        raise InvalidMethodInputError(
            "Fournir 'variance' ou 'se' (au moins un des deux est requis)."
        )
    if variance is not None and not (isinstance(variance, str) and not variance):
        _ensure_column(df, variance, "variance")
    else:
        variance = None
    if se is not None and not (isinstance(se, str) and not se):
        _ensure_column(df, se, "se")
    else:
        se = None

    keep_cols = [study_labels, effect]
    if variance is not None:
        keep_cols.append(variance)
    if se is not None and se not in keep_cols:
        keep_cols.append(se)

    clean = df[keep_cols].dropna().copy()
    if len(clean) < 2:
        raise InvalidMethodInputError(
            "La méta-analyse requiert au moins 2 études avec données complètes."
        )

    preprocessing: list[str] = []
    execution_log: list[str] = []
    n_dropped = len(df) - len(clean)
    if n_dropped > 0:
        msg = f"Suppression de {n_dropped} lignes avec valeurs manquantes."
        preprocessing.append(msg)
        execution_log.append(msg)

    labels = clean[study_labels].astype(str).tolist()
    if len(set(labels)) != len(labels):
        # Keep labels but make them unique for plotting stability
        seen: dict[str, int] = {}
        unique: list[str] = []
        for label in labels:
            count = seen.get(label, 0)
            seen[label] = count + 1
            unique.append(label if count == 0 else f"{label} ({count + 1})")
        labels = unique

    yi = _finite_float_array(clean[effect], effect)
    if variance is not None:
        vi = _finite_float_array(clean[variance], variance)
        if np.any(vi <= 0):
            raise InvalidMethodInputError(
                f"La colonne de variance '{variance}' doit contenir uniquement des valeurs > 0."
            )
    else:
        assert se is not None
        sei = _finite_float_array(clean[se], se)
        if np.any(sei <= 0):
            raise InvalidMethodInputError(
                f"La colonne d'erreur standard '{se}' doit contenir uniquement des valeurs > 0."
            )
        vi = sei ** 2

    return clean, yi, vi, labels, preprocessing, execution_log


def _z_pvalue(z: float) -> float:
    # Two-sided normal p-value without scipy dependency.
    return float(math.erfc(abs(z) / math.sqrt(2.0)))


def _run_statsmodels_meta(
    yi: np.ndarray, vi: np.ndarray, labels: list[str], model: str
) -> dict[str, Any]:
    import warnings

    from statsmodels.stats.meta_analysis import combine_effects

    method_re = "dl"
    use_t = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        res = combine_effects(yi, vi, method_re=method_re, row_names=labels, use_t=use_t)
    q_test = res.test_homogeneity()

    if model == "fixed":
        estimate = float(res.mean_effect_fe)
        se = float(res.sd_eff_w_fe)
        ci_low, ci_upp = res.conf_int(use_t=use_t)[0]
        weights = np.asarray(res.weights_rel_fe, dtype=float)
        tau2 = 0.0
        i2 = float(res.i2) * 100.0 if np.isfinite(float(res.i2)) else 0.0
    else:
        # DL: truncate tau2 at 0 for standard convention / R comparability.
        tau2 = float(max(res.tau2, 0.0))
        # recompute RE weights with truncated tau2
        w_re = 1.0 / (vi + tau2)
        w_re = w_re / w_re.sum()
        estimate = float(np.sum(w_re * yi))
        se = float(math.sqrt(1.0 / np.sum(1.0 / (vi + tau2))))
        z = 1.959963984540054
        ci_low, ci_upp = estimate - z * se, estimate + z * se
        weights = w_re
        i2 = float(res.i2) * 100.0

    q_df = int(res.df)
    q = float(res.q)
    q_pval = float(q_test.pvalue)
    i2 = max(0.0, min(100.0, i2)) if np.isfinite(i2) else 0.0
    pval = _z_pvalue(estimate / se) if se > 0 else float("nan")

    return {
        "engine": "python",
        "engine_detail": "statsmodels.stats.meta_analysis.combine_effects",
        "estimate": estimate,
        "se": se,
        "ci_lb": float(ci_low),
        "ci_ub": float(ci_upp),
        "pval": pval,
        "tau2": tau2,
        "i2": i2,
        "q": q,
        "q_df": q_df,
        "q_pval": q_pval,
        "k": len(yi),
        "method": "FE" if model == "fixed" else "DL",
        "model": model,
        "weights": [float(x) for x in weights],
        "study_estimates": [float(x) for x in yi],
        "study_variances": [float(x) for x in vi],
        "study_labels": labels,
    }


def _run_r_meta(
    df_clean: pd.DataFrame,
    effect: str,
    variance: str | None,
    se: str | None,
    model: str,
    method: str,
    labels: list[str],
) -> dict[str, Any]:
    params = {
        "effect": effect,
        "variance": variance,
        "se": se,
        "model": model,
        "method": method,
    }
    raw = call_r_script_with_data("meta_analysis.R", df_clean, params)
    if not isinstance(raw, dict):
        raise StatisticalIDEError("Le script R de méta-analyse n'a pas retourné un objet JSON valide.")
    if raw.get("error"):
        raise StatisticalIDEError(f"Erreur R (meta_analysis) : {raw['error']}")
    return {
        "engine": "r",
        "engine_detail": "metafor::rma",
        "estimate": float(raw["estimate"]),
        "se": float(raw["se"]),
        "ci_lb": float(raw["ci_lb"]),
        "ci_ub": float(raw["ci_ub"]),
        "pval": float(raw["pval"]),
        "tau2": float(raw.get("tau2", 0.0) or 0.0),
        "i2": float(raw.get("i2", 0.0) or 0.0),
        "q": float(raw["q"]),
        "q_df": int(raw["q_df"]),
        "q_pval": float(raw["q_pval"]),
        "k": int(raw["k"]),
        "method": str(raw.get("method", method)),
        "model": model,
        "weights": [float(x) for x in (raw.get("weights") or [])],
        "study_estimates": [float(x) for x in (raw.get("yi") or df_clean[effect].astype(float).tolist())],
        "study_variances": [float(x) for x in (raw.get("vi") or [])],
        "study_labels": labels,
        "r_version": raw.get("r_version"),
        "metafor_version": raw.get("metafor_version"),
    }


def run_meta_analysis(
    df: pd.DataFrame,
    effect: str,
    variance: str | None = None,
    se: str | None = None,
    study_labels: str = "study",
    model: str = "random",
    method: str = "REML",
) -> AnalysisResult:
    """Réalise une méta-analyse (effet fixe ou aléatoire).

    Args:
        df: Données contenant une ligne par étude.
        effect: Colonne des tailles d'effet.
        variance: Colonne des variances des effets (requise si ``se`` absent).
        se: Colonne des erreurs standard (alternative à ``variance``).
        study_labels: Colonne des identifiants d'étude.
        model: ``fixed`` ou ``random``.
        method: Estimateur. ``FE`` implicite en fixe ; ``DL`` (Python/statsmodels)
            ou ``REML``/autres (R/metafor) en aléatoire.

    Returns:
        ``AnalysisResult`` avec effet combiné, IC, p-valeur, Q, I², τ² et
        diagnostic ``HIGH_HETEROGENEITY`` si I² > 75 %.
    """
    model_norm = _normalize_model(model)
    method_norm = _normalize_method(method, model_norm)
    clean, yi, vi, labels, preprocessing, execution_log = _prepare_meta_data(
        df, effect, variance, se, study_labels
    )

    use_python = model_norm == "fixed" or (model_norm == "random" and method_norm == "DL")
    if use_python:
        meta = _run_statsmodels_meta(yi, vi, labels, model_norm)
        execution_log.append(
            f"Méta-analyse {model_norm} (méthode {meta['method']}) calculée via statsmodels "
            f"sur {len(clean)} études."
        )
        software_versions: dict[str, Any] = {"statsmodels": "installed", "pandas": pd.__version__}
    else:
        meta = _run_r_meta(clean, effect, variance, se, model_norm, method_norm, labels)
        execution_log.append(
            f"Méta-analyse {model_norm} (méthode {meta['method']}) calculée via R/metafor "
            f"sur {len(clean)} études."
        )
        software_versions = {
            "r": meta.get("r_version"),
            "metafor": meta.get("metafor_version"),
            "pandas": pd.__version__,
        }

    diagnostics: list[DiagnosticFinding] = []
    i2 = float(meta["i2"])
    if i2 > HIGH_HETEROGENEITY_THRESHOLD:
        diagnostics.append(
            DiagnosticFinding(
                code="HIGH_HETEROGENEITY",
                severity=Severity.WARNING,
                message=(
                    f"Hétérogénéité élevée entre études (I² = {i2:.1f} % > "
                    f"{HIGH_HETEROGENEITY_THRESHOLD:.0f} %). "
                    "L'effet combiné doit être interprété avec prudence ; "
                    "envisager une méta-régression ou une analyse en sous-groupes."
                ),
                details={
                    "i2": i2,
                    "threshold": HIGH_HETEROGENEITY_THRESHOLD,
                    "tau2": float(meta["tau2"]),
                    "q": float(meta["q"]),
                    "q_pvalue": float(meta["q_pval"]),
                    "source": _HIGH_HETEROGENEITY_SOURCE,
                },
            )
        )

    if meta["k"] < 10:
        diagnostics.append(
            DiagnosticFinding(
                code="FEW_STUDIES",
                severity=Severity.INFORMATION,
                message=(
                    f"Peu d'études incluses (k = {meta['k']}). Les estimations "
                    "d'hétérogénéité (I², τ²) et les tests de biais sont peu fiables."
                ),
                details={"k": meta["k"]},
            )
        )

    params = {
        "effect": effect,
        "variance": variance,
        "se": se,
        "study_labels": study_labels,
        "model": model_norm,
        "method": meta["method"],
    }
    generated_code = _generate_meta_code(params)

    variables: dict[str, dict[str, str]] = {
        effect: {"role": "effect"},
        study_labels: {"role": "study_label"},
    }
    if variance is not None:
        variables[variance] = {"role": "variance"}
    if se is not None and se != variance:
        variables[se] = {"role": "se"}

    return AnalysisResult(
        method=META_ANALYSIS_SPEC.method_id,
        dataset_id="",
        variables=variables,
        sample_size=meta["k"],
        preprocessing=preprocessing,
        estimates={"combined_effect": float(meta["estimate"])},
        standard_errors={"combined_effect": float(meta["se"])},
        confidence_intervals={"combined_effect": (float(meta["ci_lb"]), float(meta["ci_ub"]))},
        p_values={"combined_effect": float(meta["pval"])},
        model_metrics={
            "method_family": META_ANALYSIS_SPEC.family,
            "model": model_norm,
            "method": meta["method"],
            "engine": meta["engine"],
            "engine_detail": meta["engine_detail"],
            "k": meta["k"],
            "tau2": float(meta["tau2"]),
            "i2": float(meta["i2"]),
            "q": float(meta["q"]),
            "q_df": int(meta["q_df"]),
            "q_pvalue": float(meta["q_pval"]),
            "weights": meta["weights"],
            "tables": {
                "studies": [
                    {
                        "study": label,
                        "effect": float(y),
                        "variance": float(v),
                        "se": float(math.sqrt(v)),
                        "weight": float(w) if w is not None else None,
                    }
                    for label, y, v, w in zip(
                        labels,
                        yi,
                        vi,
                        meta["weights"] if meta["weights"] else [None] * len(labels),
                        strict=False,
                    )
                ]
            },
        },
        diagnostics=diagnostics,
        warnings=[],
        assumptions_checked=list(META_ANALYSIS_SPEC.assumptions),
        generated_code=generated_code,
        execution_log=execution_log,
        software_versions=software_versions,
    )


def plot_forest(result: AnalysisResult, title: str = "Forest plot") -> Any:
    """Trace un forest plot à partir d'un résultat de méta-analyse."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise DependencyMissingError(
            "matplotlib est requis pour tracer le forest plot. "
            "Installez-le avec : uv add matplotlib"
        ) from exc

    studies = result.model_metrics.get("tables", {}).get("studies", [])
    if not studies:
        raise InvalidMethodInputError("Le résultat ne contient pas de table d'études.")

    labels = [str(s["study"]) for s in studies]
    effects = [float(s["effect"]) for s in studies]
    ses = [float(s["se"]) for s in studies]
    weights = [float(s["weight"]) if s.get("weight") is not None else 1.0 for s in studies]
    ci_lows = [e - 1.96 * s for e, s in zip(effects, ses, strict=False)]
    ci_highs = [e + 1.96 * s for e, s in zip(effects, ses, strict=False)]

    combined = result.estimates.get("combined_effect")
    combined_ci = result.confidence_intervals.get("combined_effect")

    fig, ax = plt.subplots(figsize=(8, max(3, 0.5 * (len(labels) + 2))))
    y_pos = list(range(len(labels), 0, -1))
    max_w = max(weights) if max(weights) > 0 else 1.0
    sizes = [30 + 170 * (w / max_w) for w in weights]

    for y, eff, lo, hi, size in zip(y_pos, effects, ci_lows, ci_highs, sizes, strict=False):
        ax.plot([lo, hi], [y, y], color="black")
        ax.scatter([eff], [y], s=size, color="black", zorder=3)

    if combined is not None and combined_ci is not None:
        ax.axhline(0.5, color="gray", linewidth=0.8)
        y_combined = 0
        lo, hi = combined_ci
        ax.plot([lo, hi], [y_combined, y_combined], color="darkred", linewidth=2)
        ax.scatter([combined], [y_combined], marker="D", s=80, color="darkred", zorder=3)
        labels = [*labels, "Combiné"]
        y_pos = [*y_pos, y_combined]

    ax.axvline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Taille d'effet")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_funnel(result: AnalysisResult, title: str = "Funnel plot") -> Any:
    """Trace un funnel plot à partir d'un résultat de méta-analyse."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise DependencyMissingError(
            "matplotlib est requis pour tracer le funnel plot. "
            "Installez-le avec : uv add matplotlib"
        ) from exc

    studies = result.model_metrics.get("tables", {}).get("studies", [])
    if not studies:
        raise InvalidMethodInputError("Le résultat ne contient pas de table d'études.")

    effects = [float(s["effect"]) for s in studies]
    ses = [float(s["se"]) for s in studies]
    combined = float(result.estimates.get("combined_effect", 0.0))

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(effects, ses, color="black")
    ax.axvline(combined, color="gray", linestyle="--", linewidth=1)
    max_se = max(ses) if ses else 1.0
    se_line = np.linspace(0.001, max_se * 1.1, 100)
    ax.plot(combined + 1.96 * se_line, se_line, color="gray", linewidth=0.8)
    ax.plot(combined - 1.96 * se_line, se_line, color="gray", linewidth=0.8)
    ax.invert_yaxis()
    ax.set_xlabel("Taille d'effet")
    ax.set_ylabel("Erreur standard")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def _generate_meta_code(params: dict[str, Any]) -> str:
    return f'''# Méta-analyse (statsmodels / metafor via R)
import pandas as pd
from app.meta.meta_analysis import run_meta_analysis

df = pd.read_csv("donnees.csv")
result = run_meta_analysis(
    df,
    effect={params.get("effect")!r},
    variance={params.get("variance")!r},
    se={params.get("se")!r},
    study_labels={params.get("study_labels")!r},
    model={params.get("model")!r},
    method={params.get("method")!r},
)
print(result.estimates)
print(result.model_metrics)
'''


register_method(META_ANALYSIS_SPEC, run_meta_analysis)
register_codegen(META_ANALYSIS_SPEC.method_id, _generate_meta_code)
