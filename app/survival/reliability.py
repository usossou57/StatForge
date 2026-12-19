"""Fiabilité (Weibull, MTTF, B10) - Phase 21 T21.5."""
from __future__ import annotations

import math
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd

from app.errors import DependencyMissingError, InvalidMethodInputError
from app.results.codegen import register_codegen
from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, register_method
from app.survival.validation import validate_survival_inputs

RELIABILITY_SPEC = MethodSpec(
    method_id="weibull_reliability",
    label_fr="Analyse de Fiabilité (Weibull)",
    family="survival",
    engine="python",
    outcome_types=["duration"],
    predictor_types=[],
    min_sample_size=10,
    assumptions=[
        "Distribution de Weibull appropriée",
        "Censure à droite seulement",
        "Unités identiques et indépendantes",
    ],
    reference_impl="lifelines.WeibullFitter",
    r_reference="survival::survreg (dist='weibull')",
    phase=21,
    extra="survival",
    default_params={"confidence_level": 0.95},
)


def _generate_reliability_code(params: dict[str, Any]) -> str:
    duration = params.get("duration", "time")
    event = params.get("event", "event")
    confidence_level = params.get("confidence_level", 0.95)
    return f'''import pandas as pd
import numpy as np
import math
from lifelines import WeibullFitter

# 1. Chargement
df = pd.read_csv("donnees.csv")

# 2. Ajustement Weibull
wf = WeibullFitter(alpha={1 - confidence_level})
wf.fit(df["{duration}"], df["{event}"])

# 3. Paramètres
rho = wf.rho_  # paramètre de forme
lambda_ = wf.lambda_  # paramètre d'échelle

# 4. Métriques de fiabilité
MTTF = lambda_ * math.gamma(1 + 1/rho)
B10 = lambda_ * (-np.log(0.9))**(1/rho)

print(f"Forme (rho): {{rho:.4f}}")
print(f"Échelle (lambda): {{lambda_:.4f}}")
print(f"MTTF: {{MTTF:.2f}}")
print(f"Vie B10: {{B10:.2f}}")
print(f"Fiabilité à t=100: {{wf.survival_function_at_times(100).values[0]:.4f}}")
'''


def run_weibull_reliability(
    df: pd.DataFrame,
    duration: str,
    event: str,
    confidence_level: float = 0.95,
) -> AnalysisResult:
    try:
        from lifelines import WeibullFitter
    except ImportError as exc:
        raise DependencyMissingError(
            "L'extra 'survival' est requis pour l'analyse de fiabilité. "
            "Installez-le avec : uv add --optional survival lifelines"
        ) from exc

    execution_log: list[str] = []
    warnings: list[str] = []

    validate_survival_inputs(df, duration, event, binary_event=True)

    clean_df = df[[duration, event]].dropna()
    n_before = len(df)
    n_after = len(clean_df)

    if n_after < RELIABILITY_SPEC.min_sample_size:
        raise InvalidMethodInputError(f"Observations insuffisantes : {n_after}")

    preprocessing: list[str] = []
    if n_before != n_after:
        preprocessing.append(f"Suppression de {n_before - n_after} lignes avec NA.")

    wf = WeibullFitter(alpha=1 - confidence_level)
    wf.fit(clean_df[duration], clean_df[event])

    rho = float(wf.rho_)
    lambda_ = float(wf.lambda_)

    MTTF = lambda_ * math.gamma(1 + 1 / rho)
    B10 = lambda_ * (-np.log(0.9)) ** (1 / rho)
    B50 = lambda_ * (-np.log(0.5)) ** (1 / rho)

    t_values = [1, 10, 50, 100, 500, 1000]
    reliability_curve = []
    for t in t_values:
        R_t = float(wf.survival_function_at_times(t).values[0])
        reliability_curve.append({"time": int(t), "reliability": float(R_t)})

    # Erreurs standard et intervalles de confiance des paramètres
    summary = wf.summary
    se_lambda = float(summary.loc["lambda_", "se(coef)"])
    se_rho = float(summary.loc["rho_", "se(coef)"])
    lower_col = next(c for c in summary.columns if str(c).startswith("coef lower"))
    upper_col = next(c for c in summary.columns if str(c).startswith("coef upper"))
    lambda_ci = (
        float(summary.loc["lambda_", lower_col]),
        float(summary.loc["lambda_", upper_col]),
    )
    rho_ci = (
        float(summary.loc["rho_", lower_col]),
        float(summary.loc["rho_", upper_col]),
    )

    # Intervalles de confiance MTTF et B10 par méthode delta sur l'échelle log
    from scipy.special import digamma

    cov = wf.variance_matrix_
    var_l = float(cov.loc["lambda_", "lambda_"])
    var_r = float(cov.loc["rho_", "rho_"])
    cov_lr = float(cov.loc["lambda_", "rho_"])
    z = NormalDist().inv_cdf(1 - (1 - confidence_level) / 2)

    def _log_ci(value: float, grad_l: float, grad_r: float) -> tuple[float, float]:
        var_log = (
            grad_l**2 * var_l
            + grad_r**2 * var_r
            + 2 * grad_l * grad_r * cov_lr
        )
        if var_log < 0:
            var_log = 0.0
        se_log = math.sqrt(var_log)
        return (
            float(value * math.exp(-z * se_log)),
            float(value * math.exp(z * se_log)),
        )

    MTTF_ci = _log_ci(
        float(MTTF),
        1.0 / lambda_,
        -float(digamma(1 + 1 / rho)) / (rho**2),
    )
    log_c10 = math.log(-math.log(0.9))
    B10_ci = _log_ci(
        float(B10),
        1.0 / lambda_,
        -log_c10 / (rho**2),
    )

    execution_log = [
        f"Paramètre de forme (rho): {rho:.4f}",
        f"Paramètre d'échelle (lambda): {lambda_:.4f}",
        f"MTTF: {MTTF:.2f}",
        f"Vie B10: {B10:.2f}",
        f"Vie B50 (médiane): {B50:.2f}",
    ]

    n_obs = len(wf.durations)
    n_events = int(wf.event_observed.sum())

    model_metrics = {
        "method_family": RELIABILITY_SPEC.family,
        "n_obs_used": n_obs,
        "n_events": n_events,
        "rho": rho,
        "lambda": lambda_,
        "MTTF": float(MTTF),
        "B10": float(B10),
        "B50": float(B50),
        "MTTF_ci": MTTF_ci,
        "B10_ci": B10_ci,
        "confidence_level": confidence_level,
        "tables": {
            "reliability_curve": reliability_curve,
        },
    }

    generated_code = _generate_reliability_code({
        "duration": duration,
        "event": event,
        "confidence_level": confidence_level,
    })

    return AnalysisResult(
        method=RELIABILITY_SPEC.method_id,
        dataset_id="",
        variables={
            duration: {"role": "duration"},
            event: {"role": "event"},
        },
        sample_size=n_obs,
        preprocessing=preprocessing,
        estimates={"rho": rho, "lambda": lambda_},
        standard_errors={
            "rho": se_rho,
            "lambda": se_lambda,
        },
        confidence_intervals={
            "rho": rho_ci,
            "lambda": lambda_ci,
        },
        p_values={},
        model_metrics=model_metrics,
        diagnostics=[],
        warnings=warnings,
        assumptions_checked=RELIABILITY_SPEC.assumptions,
        generated_code=generated_code,
        execution_log=execution_log,
        software_versions={"lifelines": "installed"},
    )


register_method(RELIABILITY_SPEC, run_weibull_reliability)
register_codegen(RELIABILITY_SPEC.method_id, _generate_reliability_code)