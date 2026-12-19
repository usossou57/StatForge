"""Modèle de Cox avec Frailty (effets aléatoires) via R - Phase 21 T21.6."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from app.errors import InvalidMethodInputError
from app.results.codegen import register_codegen
from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, register_method
from app.survival.validation import validate_survival_inputs

FRAILTY_SPEC = MethodSpec(
    method_id="cox_frailty",
    label_fr="Modèle de Cox avec Frailty (via R)",
    family="survival",
    engine="r",
    outcome_types=["duration"],
    predictor_types=["continuous", "categorical"],
    min_sample_size=30,
    assumptions=[
        "Risques proportionnels",
        "Distribution gamma des frailties",
        "Indépendance entre clusters",
        "Censure non-informative",
    ],
    reference_impl="survival::coxph + frailty()",
    r_reference="survival::coxph",
    phase=21,
    extra=None,
    default_params={"cluster": None, "entry": None},
)


def _generate_frailty_code(params: dict[str, Any]) -> str:
    duration = params.get("duration", "time")
    event = params.get("event", "event")
    predictors = list(params.get("predictors", []))
    cluster = params.get("cluster", "cluster")
    entry = params.get("entry")
    r_script_path = (
        Path(__file__).resolve().parent.parent / "r_bridge" / "scripts" / "frailty.R"
    )
    r_script = r_script_path.read_text(encoding="utf-8")
    columns = [duration, event, cluster] + predictors + ([entry] if entry else [])
    return f"""import json
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

# 1. Chargement et préparation des données
df = pd.read_csv("donnees.csv")
clean_df = df[{columns!r}].dropna()

# 2. Payload pour le script R (survival::coxph + frailty)
payload = {{
    "data": clean_df.to_dict(orient="list"),
    "duration": {duration!r},
    "event": {event!r},
    "predictors": {predictors!r},
    "cluster": {cluster!r},
    "entry": {entry!r},
}}

# 3. Exécution du script R via Rscript
r_script = {r_script!r}
with tempfile.TemporaryDirectory() as tmpdir:
    input_path = Path(tmpdir) / "input.json"
    output_path = Path(tmpdir) / "output.json"
    r_path = Path(tmpdir) / "frailty.R"
    input_path.write_text(json.dumps(payload), encoding="utf-8")
    r_path.write_text(r_script, encoding="utf-8")
    subprocess.run(
        ["Rscript", str(r_path), str(input_path), str(output_path)],
        check=True,
    )
    results = json.loads(output_path.read_text(encoding="utf-8"))

print(json.dumps(results, indent=2, ensure_ascii=False))
"""


def run_cox_frailty(
    df: pd.DataFrame,
    duration: str,
    event: str,
    predictors: list[str],
    cluster: str,
    entry: str | None = None,
) -> AnalysisResult:
    from app.r_bridge.bridge import call_r_script

    execution_log: list[str] = []
    warnings: list[str] = []

    extra_columns = [cluster] + list(predictors) + ([entry] if entry else [])
    validate_survival_inputs(
        df, duration, event, binary_event=True, extra_columns=extra_columns
    )

    if len(df) > 50_000:
        raise InvalidMethodInputError("Modèle frailty via R limité à 50 000 observations.")

    vars_needed = [duration, event, cluster] + list(predictors)
    if entry:
        vars_needed.append(entry)
    clean_df = df[vars_needed].dropna()
    n_before = len(df)
    n_after = len(clean_df)

    if n_after < FRAILTY_SPEC.min_sample_size:
        raise InvalidMethodInputError(
            f"Observations insuffisantes : {n_after} < {FRAILTY_SPEC.min_sample_size}"
        )
    if clean_df[cluster].nunique() < 2:
        raise InvalidMethodInputError(
            f"La variable de cluster '{cluster}' doit contenir au moins 2 groupes."
        )

    preprocessing: list[str] = []
    if n_before != n_after:
        preprocessing.append(f"Suppression de {n_before - n_after} lignes avec NA.")
        execution_log.append(preprocessing[0])

    execution_log.append(f"Cluster: {cluster} ({clean_df[cluster].nunique()} groupes)")
    execution_log.append(f"Prédicteurs: {len(predictors)}")

    payload = {
        "data": clean_df.to_dict(orient="list"),
        "duration": duration,
        "event": event,
        "predictors": list(predictors),
        "cluster": cluster,
        "entry": entry,
    }
    r_result = call_r_script("frailty.R", payload)

    if "error" in r_result:
        raise RuntimeError(f"Modèle frailty échoué via R : {r_result['error']}")

    estimates = r_result.get("coefficients", {})
    standard_errors = r_result.get("standard_errors", {})
    p_values = r_result.get("p_values", {})

    # Sécurité au cas où jsonlite aurait sérialisé en liste au lieu de dict
    if isinstance(estimates, list):
        estimates = {str(i): v for i, v in enumerate(estimates)}
    if isinstance(standard_errors, list):
        standard_errors = {str(i): v for i, v in enumerate(standard_errors)}
    if isinstance(p_values, list):
        p_values = {str(i): v for i, v in enumerate(p_values)}

    # Exclure les entrées nulles (ex: terme frailty sans coefficient fixe)
    estimates = {
        str(k): float(v) for k, v in estimates.items() if v is not None
    }
    standard_errors = {
        str(k): float(v) for k, v in standard_errors.items() if v is not None
    }
    p_values = {
        str(k): float(v) for k, v in p_values.items() if v is not None
    }

    confidence_intervals = {}
    for term, est in estimates.items():
        se = standard_errors.get(term)
        if se is not None:
            confidence_intervals[str(term)] = (est - 1.96 * se, est + 1.96 * se)

    raw_variance = r_result.get("variance_frailty")
    variance_frailty = float("nan")
    if raw_variance is not None:
        if isinstance(raw_variance, (list, tuple)):
            if len(raw_variance) == 1:
                raw_variance = raw_variance[0]
            else:
                warnings.append(
                    "Variance du frailty non exploitable : plusieurs valeurs renvoyées par R."
                )
                raw_variance = None
        if raw_variance is not None:
            try:
                variance_frailty = float(raw_variance)
            except (TypeError, ValueError):
                warnings.append("Variance du frailty non numérique dans le retour R.")

    model_metrics = {
        "method_family": FRAILTY_SPEC.family,
        "log_likelihood": float(r_result.get("log_likelihood", 0.0)),
        "aic": float(r_result.get("aic", 0.0)),
        "bic": float(r_result.get("bic", 0.0)),
        "n_obs": int(r_result.get("n_obs", 0)),
        "n_events": int(r_result.get("n_events", 0)),
        "n_groups": int(clean_df[cluster].nunique()),
        "variance_frailty": variance_frailty,
    }

    if not r_result.get("converged", True):
        warnings.append("Le modèle n'a pas convergé de manière optimale. Envisagez de simplifier ou de centrer les prédicteurs.")
    if r_result.get("warning"):
        warnings.append(str(r_result["warning"]))
    if len(df) > 40_000:
        warnings.append("Jeu de données proche de la limite de 50 000 lignes pour le pont R.")

    code_params = {
        "duration": duration,
        "event": event,
        "predictors": list(predictors),
        "cluster": cluster,
        "entry": entry,
    }
    generated_code = _generate_frailty_code(code_params)

    return AnalysisResult(
        method=FRAILTY_SPEC.method_id,
        dataset_id="in_memory",
        variables={
            duration: {"role": "duration"},
            event: {"role": "event"},
            **{p: {"role": "predictor"} for p in predictors},
            cluster: {"role": "cluster"},
            **({entry: {"role": "entry"}} if entry else {}),
        },
        sample_size=int(r_result.get("n_obs", 0)),
        preprocessing=preprocessing,
        estimates=estimates,
        standard_errors=standard_errors,
        confidence_intervals=confidence_intervals,
        p_values=p_values,
        model_metrics=model_metrics,
        diagnostics=[],
        warnings=warnings,
        assumptions_checked=FRAILTY_SPEC.assumptions,
        generated_code=generated_code,
        execution_log=execution_log,
        software_versions={
            "python": "3.11+",
            "R": str(r_result.get("r_version", "utilisé via r_bridge (survival)")),
            "survival": str(r_result.get("survival_version", "inconnue")),
        },
    )


register_method(FRAILTY_SPEC, run_cox_frailty)
register_codegen(FRAILTY_SPEC.method_id, _generate_frailty_code)