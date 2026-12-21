"""Appariement sur score de propension et IPTW (Phase 24 T24.3).

Méthodes :
- ``run_propensity_matching`` : appariement plus proche voisin (scikit-learn),
  caliper sur le score de propension, ratio 1:k.
- ``run_iptw`` : pondération par l'inverse de probabilité de traitement.

Les deux méthodes retournent des effets ATE/ATT avec IC bootstrap et un bilan
d'équilibre avant/après dans ``model_metrics["tables"]``.

Hypothèses d'identification (à afficher, jamais à valider automatiquement) :
ignorabilité conditionnelle (pas de confusion non mesurée), chevauchement
(positivité), SUTVA/consistance.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.causal.propensity import (
    check_covariate_balance,
    check_overlap,
    estimate_propensity_scores,
)
from app.diagnostics.models import DiagnosticFinding, Severity
from app.errors import DependencyMissingError, InvalidMethodInputError
from app.results.codegen import register_codegen
from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, register_method

CAUSAL_WARNINGS = [
    "Hypothèse d'identification : ignorabilité conditionnelle (absence de confusion non mesurée).",
    "Hypothèse d'identification : chevauchement/positivité (0 < P(T=1|X) < 1).",
    "Hypothèse d'identification : SUTVA/consistance (pas d'interférence, traitement bien défini).",
    "Résultat associatif sous ces hypothèses ; ne constitue pas une preuve causale.",
]

MATCHING_SPEC = MethodSpec(
    method_id="propensity_matching",
    label_fr="Appariement sur score de propension",
    family="causal",
    engine="python",
    outcome_types=["continuous", "binary"],
    predictor_types=["continuous", "binary", "categorical"],
    min_sample_size=20,
    assumptions=list(CAUSAL_WARNINGS),
    reference_impl="scikit-learn NearestNeighbors + logit statsmodels",
    r_reference="MatchIt::matchit",
    phase=24,
    extra="causal",
    default_params={"caliper": 0.2, "ratio": 1, "random_state": 0},
)

IPTW_SPEC = MethodSpec(
    method_id="iptw",
    label_fr="Pondération IPTW",
    family="causal",
    engine="python",
    outcome_types=["continuous", "binary"],
    predictor_types=["continuous", "binary", "categorical"],
    min_sample_size=20,
    assumptions=list(CAUSAL_WARNINGS),
    reference_impl="statsmodels Logit + weighted means",
    r_reference="WeightIt::weightit",
    phase=24,
    extra="causal",
    default_params={"stabilized": True, "trim": None},
)


def _require_sklearn_nn() -> Any:
    try:
        from sklearn.neighbors import NearestNeighbors
    except ImportError as exc:
        raise DependencyMissingError(
            "scikit-learn est requis pour l'appariement. "
            "Installez-le avec : uv add scikit-learn"
        ) from exc
    return NearestNeighbors


def _validate_binary_treatment(df: pd.DataFrame, treatment: str) -> pd.Series:
    if treatment not in df.columns:
        raise InvalidMethodInputError(f"Colonne treatment '{treatment}' absente des données.")
    s = df[treatment]
    if s.isna().any():
        raise InvalidMethodInputError(f"La variable de traitement '{treatment}' contient des valeurs manquantes.")
    unique = set(pd.Series(s.unique()).dropna().tolist())
    if unique.issubset({0, 1}):
        return s.astype(int)
    if len(unique) != 2:
        raise InvalidMethodInputError(f"La variable de traitement '{treatment}' doit être binaire.")
    ordered = sorted(unique, key=lambda x: str(x))
    return s.map({ordered[0]: 0, ordered[1]: 1}).astype(int)


def _prepare_causal_df(
    df: pd.DataFrame, treatment: str, outcome: str, covariates: list[str]
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    if not isinstance(df, pd.DataFrame):
        raise InvalidMethodInputError("Le paramètre 'df' doit être un pandas DataFrame.")
    for col, role in [(treatment, "treatment"), (outcome, "outcome")]:
        if col not in df.columns:
            raise InvalidMethodInputError(f"Colonne {role} '{col}' absente des données.")
    if not isinstance(covariates, list) or not covariates:
        raise InvalidMethodInputError("Le paramètre 'covariates' doit contenir au moins une colonne.")
    for cov in covariates:
        if cov not in df.columns:
            raise InvalidMethodInputError(f"Colonne covariate '{cov}' absente des données.")

    cols = [treatment, outcome, *covariates]
    clean = df[cols].dropna().copy()
    if len(clean) < 20:
        raise InvalidMethodInputError(
            "Pas assez d'observations complètes pour l'analyse causale (minimum 20)."
        )
    t = _validate_binary_treatment(clean, treatment)
    clean[treatment] = t
    y = pd.to_numeric(clean[outcome], errors="coerce")
    if y.isna().any():
        raise InvalidMethodInputError(f"La variable outcome '{outcome}' doit être numérique.")
    clean[outcome] = y.astype(float)
    if t.nunique() < 2:
        raise InvalidMethodInputError("Les deux groupes de traitement doivent être présents.")
    if (t == 1).sum() < 2 or (t == 0).sum() < 2:
        raise InvalidMethodInputError("Chaque groupe de traitement doit contenir au moins 2 observations.")
    return clean, clean[treatment].astype(int), clean[outcome].astype(float), clean[covariates]


def _effect_from_weights(y: np.ndarray, t: np.ndarray, w: np.ndarray) -> dict[str, float]:
    # ATE
    wt1 = w * t
    wt0 = w * (1 - t)
    mu1 = float(np.sum(wt1 * y) / np.sum(wt1))
    mu0 = float(np.sum(wt0 * y) / np.sum(wt0))
    ate = mu1 - mu0
    # ATT: treated unweighted, controls weighted
    att_mu1 = float(np.mean(y[t == 1]))
    w0_att = w[t == 0]
    y0 = y[t == 0]
    att_mu0 = float(np.sum(w0_att * y0) / np.sum(w0_att))
    att = att_mu1 - att_mu0
    return {"ate": ate, "att": att, "mu1_ate": mu1, "mu0_ate": mu0, "mu1_att": att_mu1, "mu0_att": att_mu0}


def run_propensity_matching(
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
    covariates: list[str],
    caliper: float = 0.2,
    ratio: int = 1,
    random_state: int = 0,
) -> AnalysisResult:
    """Appariement plus proche voisin sur score de propension."""
    NearestNeighbors = _require_sklearn_nn()
    if not isinstance(caliper, (int, float)) or caliper <= 0:
        raise InvalidMethodInputError("Le paramètre 'caliper' doit être > 0.")
    if not isinstance(ratio, int) or ratio < 1:
        raise InvalidMethodInputError("Le paramètre 'ratio' doit être un entier >= 1.")

    clean, _, _, _ = _prepare_causal_df(df, treatment, outcome, covariates)
    ps = estimate_propensity_scores(clean, treatment, covariates)
    clean = clean.copy()
    clean["_ps"] = ps
    overlap = check_overlap(ps, treatment=clean[treatment])
    balance_before = check_covariate_balance(clean, treatment, covariates)

    treated = clean[clean[treatment] == 1]
    controls = clean[clean[treatment] == 0]
    nn = NearestNeighbors(n_neighbors=min(ratio, len(controls)), metric="euclidean")
    nn.fit(controls[["_ps"]].to_numpy())
    _distances, _indices = nn.kneighbors(treated[["_ps"]].to_numpy())

    def _match(source: pd.DataFrame, target: pd.DataFrame) -> tuple[list[float], list[Any], list[Any]]:
        if len(target) == 0:
            return [], [], []
        nn_local = NearestNeighbors(n_neighbors=min(ratio, len(target)), metric="euclidean")
        nn_local.fit(target[["_ps"]].to_numpy())
        dists, neigh = nn_local.kneighbors(source[["_ps"]].to_numpy())
        local_diffs: list[float] = []
        src_idx: list[Any] = []
        tgt_idx: list[Any] = []
        for i, (ds, ns) in enumerate(zip(dists, neigh, strict=False)):
            kept = [(d, j) for d, j in zip(ds, ns, strict=False) if float(d) <= float(caliper)]
            if not kept:
                continue
            s_idx = source.index[i]
            src_idx.append(s_idx)
            target_mean = float(np.mean([clean.loc[target.index[int(j)], outcome] for _, j in kept]))
            # diff is source(treated group meaning) - target; caller sets direction
            local_diffs.append(float(clean.loc[s_idx, outcome]) - target_mean)
            for _, j in kept:
                tgt_idx.append(target.index[int(j)])
        return local_diffs, src_idx, tgt_idx

    att_diffs, matched_treated_indices, matched_control_indices = _match(treated, controls)
    if not att_diffs:
        raise InvalidMethodInputError(
            "Aucun appariement trouvé avec ce caliper. Augmentez 'caliper' ou vérifiez le chevauchement."
        )
    att_arr = np.array(att_diffs, dtype=float)
    att = float(np.mean(att_arr))

    # ATC: match controls to treated, then effect on controls is treated_match - control
    atc_diffs_raw, _, _ = _match(controls, treated)
    if atc_diffs_raw:
        # atc_diffs_raw are control - treated_match_mean => ATC = -mean(atc_diffs_raw)
        atc_arr = -np.array(atc_diffs_raw, dtype=float)
        atc = float(np.mean(atc_arr))
        p_treat = float((clean[treatment] == 1).mean())
        ate = float(p_treat * att + (1 - p_treat) * atc)
    else:
        atc_arr = None
        ate = att

    rng = np.random.default_rng(random_state)
    boot_att = []
    boot_ate = []
    for _ in range(300):
        s_att = att_arr[rng.integers(0, len(att_arr), size=len(att_arr))]
        b_att = float(np.mean(s_att))
        boot_att.append(b_att)
        if atc_arr is not None:
            s_atc = atc_arr[rng.integers(0, len(atc_arr), size=len(atc_arr))]
            boot_ate.append(float(p_treat * b_att + (1 - p_treat) * float(np.mean(s_atc))))
        else:
            boot_ate.append(b_att)
    ci_att = (float(np.quantile(boot_att, 0.025)), float(np.quantile(boot_att, 0.975)))
    ci_ate = (float(np.quantile(boot_ate, 0.025)), float(np.quantile(boot_ate, 0.975)))

    matched_index = list(dict.fromkeys([*matched_treated_indices, *matched_control_indices]))
    matched_df = clean.loc[matched_index]
    balance_after = check_covariate_balance(matched_df, treatment, covariates)

    diagnostics = [*overlap["diagnostics"], *balance_before["diagnostics"]]
    # after balance
    for d in balance_after["diagnostics"]:
        diagnostics.append(DiagnosticFinding(code=d.code, severity=d.severity, message="[Après appariement] " + d.message, details={"phase": "after", **d.details}))

    n_unmatched = int((clean[treatment] == 1).sum() - len(att_diffs))
    if n_unmatched > 0:
        diagnostics.append(DiagnosticFinding(code="UNMATCHED_TREATED", severity=Severity.WARNING,
            message=f"{n_unmatched} traité(s) non appariés avec le caliper {caliper}.",
            details={"n_unmatched_treated": n_unmatched, "caliper": caliper}))

    return AnalysisResult(
        method=MATCHING_SPEC.method_id,
        dataset_id="",
        variables={treatment: {"role": "treatment"}, outcome: {"role": "outcome"}, **{c: {"role": "covariate"} for c in covariates}},
        sample_size=len(clean),
        preprocessing=[f"Score de propension estimé par logit sur {len(covariates)} covariable(s)."],
        estimates={"att": att, "ate": ate},
        standard_errors={},
        confidence_intervals={"att": ci_att, "ate": ci_ate},
        p_values={},
        model_metrics={
            "method_family": MATCHING_SPEC.family,
            "caliper": float(caliper),
            "ratio": int(ratio),
            "n_treated": int((clean[treatment] == 1).sum()),
            "n_control": int((clean[treatment] == 0).sum()),
            "n_matched_treated": len(att_diffs),
            "n_matched_total": len(matched_index),
            "tables": {
                "balance_before": balance_before["table"].to_dict(orient="records"),
                "balance_after": balance_after["table"].to_dict(orient="records"),
                "overlap_summary": [overlap["summary"]],
            },
        },
        diagnostics=diagnostics,
        warnings=list(CAUSAL_WARNINGS),
        assumptions_checked=list(MATCHING_SPEC.assumptions),
        generated_code=_generate_matching_code({"treatment": treatment, "outcome": outcome, "covariates": covariates, "caliper": caliper, "ratio": ratio, "random_state": random_state}),
        execution_log=[f"Appariement 1:{ratio} plus proche voisin réalisé (caliper={caliper})."],
        software_versions={"scikit-learn": "installed", "statsmodels": "installed", "pandas": pd.__version__},
    )


def run_iptw(
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
    covariates: list[str],
    stabilized: bool = True,
    trim: float | None = None,
    random_state: int = 0,
) -> AnalysisResult:
    """Estimation ATE/ATT par IPTW."""
    clean, t, y, _ = _prepare_causal_df(df, treatment, outcome, covariates)
    ps = estimate_propensity_scores(clean, treatment, covariates)
    overlap = check_overlap(ps, treatment=clean[treatment])
    balance_before = check_covariate_balance(clean, treatment, covariates)

    t_arr = t.to_numpy(dtype=float)
    y_arr = y.to_numpy(dtype=float)
    ps_arr = ps.to_numpy(dtype=float)

    p_treat = float(np.mean(t_arr))
    if stabilized:
        w_ate = np.where(t_arr == 1, p_treat / ps_arr, (1 - p_treat) / (1 - ps_arr))
    else:
        w_ate = np.where(t_arr == 1, 1 / ps_arr, 1 / (1 - ps_arr))

    trim_info = None
    mask = np.ones(len(clean), dtype=bool)
    if trim is not None:
        if not isinstance(trim, (int, float)) or not (0 < float(trim) < 0.5):
            raise InvalidMethodInputError("Le paramètre 'trim' doit être dans (0, 0.5).")
        lo = float(np.quantile(ps_arr, trim))
        hi = float(np.quantile(ps_arr, 1 - trim))
        mask = (ps_arr >= lo) & (ps_arr <= hi)
        trim_info = {"trim": float(trim), "lower_ps": lo, "upper_ps": hi, "n_trimmed": int((~mask).sum())}
        if mask.sum() < 20:
            raise InvalidMethodInputError("Trop peu d'observations après trim des scores de propension.")

    t_m = t_arr[mask]
    y_m = y_arr[mask]
    w_m = w_ate[mask]

    effects = _effect_from_weights(y_m, t_m, w_m)

    # bootstrap
    rng = np.random.default_rng(random_state)
    boot_ate, boot_att = [], []
    n = len(y_m)
    for _ in range(300):
        idx = rng.integers(0, n, size=n)
        try:
            e = _effect_from_weights(y_m[idx], t_m[idx], w_m[idx])
        except (ValueError, ZeroDivisionError, FloatingPointError):
            continue
        boot_ate.append(e["ate"])
        boot_att.append(e["att"])
    ci_ate = (float(np.quantile(boot_ate, 0.025)), float(np.quantile(boot_ate, 0.975))) if boot_ate else None
    ci_att = (float(np.quantile(boot_att, 0.025)), float(np.quantile(boot_att, 0.975))) if boot_att else None

    clean_m = clean.loc[mask].copy()
    balance_after = check_covariate_balance(clean_m, treatment, covariates, weights=pd.Series(w_m, index=clean_m.index))

    diagnostics = [*overlap["diagnostics"], *balance_before["diagnostics"]]
    for d in balance_after["diagnostics"]:
        diagnostics.append(DiagnosticFinding(code=d.code, severity=d.severity, message="[Après IPTW] " + d.message, details={"phase": "after", **d.details}))
    # extreme weights
    if float(np.max(w_m)) > 20:
        diagnostics.append(DiagnosticFinding(code="EXTREME_IPTW_WEIGHTS", severity=Severity.WARNING,
            message="Des poids IPTW extrêmes (>20) ont été observés ; l'estimation peut être instable.",
            details={"max_weight": float(np.max(w_m))}))

    return AnalysisResult(
        method=IPTW_SPEC.method_id,
        dataset_id="",
        variables={treatment: {"role": "treatment"}, outcome: {"role": "outcome"}, **{c: {"role": "covariate"} for c in covariates}},
        sample_size=int(mask.sum()),
        preprocessing=[f"Score de propension estimé par logit sur {len(covariates)} covariable(s)."],
        estimates={"ate": float(effects["ate"]), "att": float(effects["att"])},
        standard_errors={},
        confidence_intervals={"ate": ci_ate, "att": ci_att},
        p_values={},
        model_metrics={
            "method_family": IPTW_SPEC.family,
            "stabilized": bool(stabilized),
            "trim": trim_info,
            "n_treated": int((t_m == 1).sum()),
            "n_control": int((t_m == 0).sum()),
            "weight_summary": {
                "min": float(np.min(w_m)), "max": float(np.max(w_m)), "mean": float(np.mean(w_m)),
            },
            "tables": {
                "balance_before": balance_before["table"].to_dict(orient="records"),
                "balance_after": balance_after["table"].to_dict(orient="records"),
                "overlap_summary": [overlap["summary"]],
            },
        },
        diagnostics=diagnostics,
        warnings=list(CAUSAL_WARNINGS),
        assumptions_checked=list(IPTW_SPEC.assumptions),
        generated_code=_generate_iptw_code({"treatment": treatment, "outcome": outcome, "covariates": covariates, "stabilized": stabilized, "trim": trim, "random_state": random_state}),
        execution_log=["Estimation IPTW réalisée (logit + pondération)."],
        software_versions={"statsmodels": "installed", "pandas": pd.__version__},
    )


def _generate_matching_code(params: dict[str, Any]) -> str:
    return f'''# Appariement sur score de propension (Phase 24)
import pandas as pd
from app.causal.matching import run_propensity_matching

df = pd.read_csv("donnees.csv")
result = run_propensity_matching(
    df,
    treatment={params.get("treatment")!r},
    outcome={params.get("outcome")!r},
    covariates={params.get("covariates")!r},
    caliper={params.get("caliper", 0.2)!r},
    ratio={params.get("ratio", 1)!r},
    random_state={params.get("random_state", 0)!r},
)
print(result.estimates)
'''


def _generate_iptw_code(params: dict[str, Any]) -> str:
    return f'''# IPTW (Phase 24)
import pandas as pd
from app.causal.matching import run_iptw

df = pd.read_csv("donnees.csv")
result = run_iptw(
    df,
    treatment={params.get("treatment")!r},
    outcome={params.get("outcome")!r},
    covariates={params.get("covariates")!r},
    stabilized={params.get("stabilized", True)!r},
    trim={params.get("trim")!r},
    random_state={params.get("random_state", 0)!r},
)
print(result.estimates)
'''


register_method(MATCHING_SPEC, run_propensity_matching)
register_method(IPTW_SPEC, run_iptw)
register_codegen(MATCHING_SPEC.method_id, _generate_matching_code)
register_codegen(IPTW_SPEC.method_id, _generate_iptw_code)
