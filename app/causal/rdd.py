"""Régression sur discontinuité (Phase 24 T24.6).

Utilise ``rdrobust`` pour l'estimation locale polynomiale.

Hypothèses d'identification : continuité des potentiels résultats au seuil,
absence de manipulation de la variable d'affectation, pas d'autre discontinuité
au seuil. Le test de densité/manipulation doit être vérifié.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.diagnostics.models import DiagnosticFinding, Severity
from app.errors import DependencyMissingError, InvalidMethodInputError
from app.results.codegen import register_codegen
from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, register_method

CAUSAL_WARNINGS = [
    "Hypothèse d'identification : continuité des résultats potentiels au seuil.",
    "Hypothèse d'identification : absence de manipulation de la variable d'affectation.",
    "Hypothèse d'identification : pas d'autre discontinuité au seuil (covariables, traitements).",
    "Vérifier le test de densité de la variable d'affectation (McCrary/rddensity) ; non exécuté automatiquement.",
    "Résultat local au seuil (LATE local) ; ne constitue pas une preuve causale globale.",
]

RDD_SPEC = MethodSpec(
    method_id="rdd",
    label_fr="Régression sur discontinuité (RDD)",
    family="causal",
    engine="python",
    outcome_types=["continuous"],
    predictor_types=["continuous"],
    min_sample_size=30,
    assumptions=list(CAUSAL_WARNINGS),
    reference_impl="rdrobust",
    r_reference="rdrobust::rdrobust",
    phase=24,
    extra="causal",
    default_params={"bandwidth": None},
)


def run_rdd(
    df: pd.DataFrame,
    outcome: str,
    running_variable: str,
    cutoff: float,
    bandwidth: float | None = None,
) -> AnalysisResult:
    """Estime un effet RDD local via rdrobust."""
    try:
        from rdrobust import rdrobust
    except ImportError as exc:
        raise DependencyMissingError(
            "rdrobust est requis pour la RDD. Installez-le avec : uv add --optional causal rdrobust"
        ) from exc

    if not isinstance(df, pd.DataFrame):
        raise InvalidMethodInputError("Le paramètre 'df' doit être un pandas DataFrame.")
    for col, role in [(outcome, "outcome"), (running_variable, "running_variable")]:
        if col not in df.columns:
            raise InvalidMethodInputError(f"Colonne {role} '{col}' absente des données.")
    if not isinstance(cutoff, (int, float)) or not np.isfinite(float(cutoff)):
        raise InvalidMethodInputError("Le paramètre 'cutoff' doit être numérique fini.")
    if bandwidth is not None and (not isinstance(bandwidth, (int, float)) or float(bandwidth) <= 0):
        raise InvalidMethodInputError("Le paramètre 'bandwidth' doit être > 0 ou None.")

    clean = df[[outcome, running_variable]].dropna().copy()
    if len(clean) < 30:
        raise InvalidMethodInputError("Pas assez d'observations complètes pour la RDD (minimum 30).")
    clean[outcome] = pd.to_numeric(clean[outcome], errors="coerce")
    clean[running_variable] = pd.to_numeric(clean[running_variable], errors="coerce")
    if clean[[outcome, running_variable]].isna().any().any():
        raise InvalidMethodInputError("outcome et running_variable doivent être numériques.")

    y = clean[outcome].to_numpy(dtype=float)
    x = clean[running_variable].to_numpy(dtype=float)
    c = float(cutoff)

    kwargs: dict[str, Any] = {"y": y, "x": x, "c": c}
    if bandwidth is not None:
        kwargs["h"] = float(bandwidth)

    try:
        res = rdrobust(**kwargs)
    except Exception as exc:
        raise InvalidMethodInputError(f"Échec de l'estimation rdrobust : {exc}") from exc

    def _get(obj: Any, row: str, col: str | int = 0) -> float:
        try:
            val = obj.loc[row].iloc[col] if hasattr(obj, "loc") else obj[row][col]
            return float(val)
        except (KeyError, IndexError, TypeError, ValueError):
            return float("nan")

    # res.coef/se/ci/pv are DataFrames indexed by Conventional/Bias-Corrected/Robust
    coef_conv = _get(res.coef, "Conventional")
    coef_robust = _get(res.coef, "Robust")
    se_conv = _get(res.se, "Conventional")
    se_robust = _get(res.se, "Robust")
    ci_low = _get(res.ci, "Robust", 0)
    ci_high = _get(res.ci, "Robust", 1)
    pv_robust = _get(res.pv, "Robust")
    bw_left = float(res.bws.loc["h", "left"]) if hasattr(res.bws, "loc") else float("nan")
    bw_right = float(res.bws.loc["h", "right"]) if hasattr(res.bws, "loc") else float("nan")

    # Simple density/manipulation warning diagnostic (not a formal McCrary test)
    window = bw_left if np.isfinite(bw_left) and bw_left > 0 else float(np.std(x) * 0.5)
    left_n = int(np.sum((x >= c - window) & (x < c)))
    right_n = int(np.sum((x >= c) & (x <= c + window)))
    ratio = (right_n / left_n) if left_n > 0 else float("inf")
    diagnostics: list[DiagnosticFinding] = []
    if left_n > 0 and right_n > 0 and (ratio > 1.5 or ratio < (1 / 1.5)):
        diagnostics.append(DiagnosticFinding(
            code="RDD_DENSITY_IMBALANCE",
            severity=Severity.WARNING,
            message=(
                "Déséquilibre du nombre d'observations autour du seuil dans la bande passante "
                f"(gauche={left_n}, droite={right_n}). Vérifiez un test de manipulation "
                "(McCrary/rddensity)."
            ),
            details={"left_n": left_n, "right_n": right_n, "window": window, "ratio": ratio},
        ))

    return AnalysisResult(
        method=RDD_SPEC.method_id,
        dataset_id="",
        variables={outcome: {"role": "outcome"}, running_variable: {"role": "running_variable"}},
        sample_size=len(clean),
        preprocessing=[],
        estimates={"rdd_effect_robust": coef_robust, "rdd_effect_conventional": coef_conv},
        standard_errors={"rdd_effect_robust": se_robust, "rdd_effect_conventional": se_conv},
        confidence_intervals={"rdd_effect_robust": (ci_low, ci_high)},
        p_values={"rdd_effect_robust": pv_robust},
        model_metrics={
            "method_family": RDD_SPEC.family,
            "cutoff": c,
            "bandwidth_left": bw_left,
            "bandwidth_right": bw_right,
            "n_left_window": left_n,
            "n_right_window": right_n,
            "n_obs": len(clean),
        },
        diagnostics=diagnostics,
        warnings=list(CAUSAL_WARNINGS),
        assumptions_checked=list(RDD_SPEC.assumptions),
        generated_code=_generate_rdd_code({"outcome": outcome, "running_variable": running_variable, "cutoff": c, "bandwidth": bandwidth}),
        execution_log=["RDD estimée via rdrobust (inférence robuste)."],
        software_versions={"rdrobust": "installed", "pandas": pd.__version__},
    )


def _generate_rdd_code(params: dict[str, Any]) -> str:
    return f'''# Régression sur discontinuité (Phase 24)
import pandas as pd
from app.causal.rdd import run_rdd

df = pd.read_csv("donnees.csv")
result = run_rdd(df, outcome={params.get("outcome")!r}, running_variable={params.get("running_variable")!r}, cutoff={params.get("cutoff")!r}, bandwidth={params.get("bandwidth")!r})
print(result.estimates)
'''


register_method(RDD_SPEC, run_rdd)
register_codegen(RDD_SPEC.method_id, _generate_rdd_code)
