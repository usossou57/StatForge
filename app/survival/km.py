"""Kaplan-Meier et test de log-rank (Phase 21 - T21.1).

Implémente :
- Estimation de Kaplan-Meier de la fonction de survie
- Test de log-rank pour comparer des groupes
- Médiane de survie avec IC
- Table de survie détaillée
- Graphique des courbes de survie
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.diagnostics.checks_survival import check_survival_censoring
from app.errors import DependencyMissingError, InvalidMethodInputError
from app.results.codegen import register_codegen
from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, register_method
from app.survival.validation import validate_survival_inputs

KM_SPEC = MethodSpec(
    method_id="kaplan_meier",
    label_fr="Estimation de Kaplan-Meier",
    family="survival",
    engine="python",
    outcome_types=["duration"],
    predictor_types=[],
    min_sample_size=10,
    assumptions=[
        "Censure indépendante",
        "Risques proportionnels (pour log-rank)",
        "Temps de survie > 0",
    ],
    reference_impl="lifelines.KaplanMeierFitter",
    r_reference="survival::survfit",
    phase=21,
    extra="survival",
    default_params={"confidence_level": 0.95},
)

LOGRANK_SPEC = MethodSpec(
    method_id="logrank_test",
    label_fr="Test de Log-Rank",
    family="survival",
    engine="python",
    outcome_types=["duration"],
    predictor_types=["categorical"],
    min_sample_size=10,
    assumptions=[
        "Censure indépendante",
        "Risques proportionnels",
        "Groupes indépendants",
    ],
    reference_impl="lifelines.statistics.logrank_test",
    r_reference="survival::survdiff",
    phase=21,
    extra="survival",
    default_params={},
)


def _generate_km_code(params: dict[str, Any]) -> str:
    """Génère un script Python autonome reproduisant l'analyse (T13)."""
    duration = params.get("duration", "time")
    event = params.get("event", "event")
    group = params.get("group")
    confidence_level = params.get("confidence_level", 0.95)

    if group is not None:
        km_block = f"""# 2. Kaplan-Meier par groupe
groups = df["{group}"].unique()
for g in groups:
    mask = df["{group}"] == g
    kmf.fit(
        df.loc[mask, "{duration}"],
        df.loc[mask, "{event}"],
        label=str(g),
    )
    print(f"Groupe {{g}} - Médiane: {{kmf.median_survival_time_}}")
    print(kmf.survival_function_)"""
        logrank_block = f"""
# 3. Test de log-rank (si exactement deux groupes)
if len(groups) == 2:
    mask1 = df["{group}"] == groups[0]
    mask2 = df["{group}"] == groups[1]
    results = logrank_test(
        df.loc[mask1, "{duration}"],
        df.loc[mask2, "{duration}"],
        df.loc[mask1, "{event}"],
        df.loc[mask2, "{event}"],
    )
    print(f"Log-rank p-value: {{results.p_value}}")"""
    else:
        km_block = f"""# 2. Kaplan-Meier global
kmf.fit(df["{duration}"], df["{event}"])
print(f"Médiane globale: {{kmf.median_survival_time_}}")
print(kmf.survival_function_)"""
        logrank_block = ""

    return f"""import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test

# 1. Chargement
df = pd.read_csv("donnees.csv")

# 2. Estimation
kmf = KaplanMeierFitter(alpha={1 - confidence_level})
{km_block}
{logrank_block}
"""


def _generate_logrank_code(params: dict[str, Any]) -> str:
    """Génère un script Python autonome pour le test de log-rank."""
    duration = params.get("duration", "time")
    event = params.get("event", "event")
    group = params.get("group", "group")
    return f"""import pandas as pd
from lifelines.statistics import logrank_test

# 1. Chargement
df = pd.read_csv("donnees.csv")
df = df[["{duration}", "{event}", "{group}"]].dropna()

# 2. Test de log-rank entre les deux groupes
groups = df["{group}"].unique()
mask1 = df["{group}"] == groups[0]
mask2 = df["{group}"] == groups[1]
results = logrank_test(
    df.loc[mask1, "{duration}"],
    df.loc[mask2, "{duration}"],
    df.loc[mask1, "{event}"],
    df.loc[mask2, "{event}"],
)
print(f"Groupes comparés : {{groups[0]}} vs {{groups[1]}}")
print(f"Chi2 = {{results.test_statistic:.6f}}, p = {{results.p_value:.6g}}")
"""


def _median_confidence_interval(
    kmf: Any,
) -> tuple[float | None, float | None]:
    """Calcule l'IC de la médiane par inversion de l'IC de la survie.

    Méthode de Brookmeyer-Crowley : l'ensemble des temps pour lesquels 0,5
    appartient à l'intervalle de confiance de S(t) est
    ``[t_inf, t_sup]`` où ``t_inf`` est le premier temps où la borne
    inférieure de la survie passe sous 0,5 et ``t_sup`` le premier temps où
    la borne supérieure de la survie passe sous 0,5.
    """
    if np.isnan(kmf.median_survival_time_):
        return (None, None)
    ci = getattr(kmf, "confidence_interval_", None)
    if ci is None or ci.empty or ci.shape[1] < 2:
        return (None, None)
    lower_ci = ci.iloc[:, 0]
    upper_ci = ci.iloc[:, 1]

    mask_lower = lower_ci <= 0.5
    mask_upper = upper_ci <= 0.5
    lower_bound = float(ci.index[mask_lower][0]) if mask_lower.any() else None
    upper_bound = float(ci.index[mask_upper][0]) if mask_upper.any() else None
    return (lower_bound, upper_bound)


def run_kaplan_meier(
    df: pd.DataFrame,
    duration: str,
    event: str,
    group: str | None = None,
    confidence_level: float = 0.95,
) -> AnalysisResult:
    """Exécute une estimation de Kaplan-Meier.

    Args:
        df: DataFrame contenant les données.
        duration: Nom de la variable de temps (durée).
        event: Nom de la variable indicatrice d'événement (1=événement, 0=censuré).
        group: Variable de regroupement optionnelle pour courbes stratifiées.
        confidence_level: Niveau de confiance pour les IC (défaut 0.95).

    Returns:
        AnalysisResult avec courbes de survie, médiane et table de survie.
    """
    try:
        from lifelines import KaplanMeierFitter
    except ImportError as exc:
        raise DependencyMissingError(
            "l'extra 'survival' est requis pour Kaplan-Meier. "
            "Installez-le avec : uv add --optional survival lifelines"
        ) from exc

    if group is not None:
        validate_survival_inputs(
            df, duration, event, binary_event=True, extra_columns=[group]
        )
    else:
        validate_survival_inputs(df, duration, event, binary_event=True)

    execution_log: list[str] = []
    warnings: list[str] = []

    # Validation de la convention de survie
    if not pd.api.types.is_numeric_dtype(df[duration]):
        raise InvalidMethodInputError(
            f"La variable durée '{duration}' doit être numérique."
        )

    if not set(df[event].dropna().unique()).issubset({0, 1}):
        raise InvalidMethodInputError(
            f"La variable événement '{event}' doit contenir uniquement 0 et 1."
        )

    # Nettoyage
    vars_needed = [duration, event] + ([group] if group else [])
    clean_df = df[vars_needed].dropna()
    n_before = len(df)
    n_after = len(clean_df)

    if n_after < KM_SPEC.min_sample_size:
        raise InvalidMethodInputError(
            f"Observations insuffisantes : {n_after} < {KM_SPEC.min_sample_size}"
        )

    preprocessing: list[str] = []
    if n_before != n_after:
        preprocessing.append(f"Suppression de {n_before - n_after} lignes avec NA.")
        execution_log.append(preprocessing[0])

    execution_log.append(f"Variable durée: {duration}, événement: {event}")
    if group:
        execution_log.append(f"Stratification par: {group}")

    # 2. Kaplan-Meier
    kmf = KaplanMeierFitter(alpha=1 - confidence_level)
    diagnostics = check_survival_censoring(clean_df, duration, event, group)

    if group is None:
        # Estimation globale
        kmf.fit(clean_df[duration], clean_df[event], label="Global")
        survival_func = kmf.survival_function_.reset_index()
        survival_func.columns = ["time", "survival_prob"]
        median_surv = kmf.median_survival_time_
        median_ci = _median_confidence_interval(kmf)
        execution_log.append(f"Médiane de survie: {median_surv}")

        model_metrics: dict[str, Any] = {
            "method_family": KM_SPEC.family,
            "n_obs_used": n_after,
            "n_obs_dropped": n_before - n_after,
            "median_survival": float(median_surv) if not np.isnan(median_surv) else None,
            "median_survival_ci": median_ci,
            "confidence_level": confidence_level,
            "tables": {
                "survival_table": survival_func.to_dict(orient="records"),
            },
        }
    else:
        # Par groupes
        groups = clean_df[group].unique()
        if len(groups) > 10:
            warnings.append(
                f"Beaucoup de groupes ({len(groups)}), graphique potentiellement illisible."
            )

        survival_dfs = []
        median_results: dict[str, float | None] = {}
        median_ci_results: dict[str, tuple[float | None, float | None]] = {}
        for g in groups:
            mask = clean_df[group] == g
            g_df = clean_df[mask]
            kmf.fit(g_df[duration], g_df[event], label=str(g))
            sf = kmf.survival_function_.reset_index()
            sf.columns = ["time", "survival_prob"]
            sf[group] = g
            survival_dfs.append(sf)
            med = kmf.median_survival_time_
            median_results[str(g)] = float(med) if not np.isnan(med) else None
            median_ci_results[str(g)] = _median_confidence_interval(kmf)

        combined_sf = pd.concat(survival_dfs, ignore_index=True)
        execution_log.append(f"Médianes par groupe: {median_results}")

        model_metrics = {
            "method_family": KM_SPEC.family,
            "n_obs_used": n_after,
            "n_obs_dropped": n_before - n_after,
            "n_groups": len(groups),
            "median_survival_by_group": median_results,
            "median_survival_ci_by_group": median_ci_results,
            "confidence_level": confidence_level,
            "tables": {
                "survival_table": combined_sf.to_dict(orient="records"),
            },
        }

    generated_code = _generate_km_code({
        "duration": duration,
        "event": event,
        "group": group,
        "confidence_level": confidence_level,
    })

    return AnalysisResult(
        method=KM_SPEC.method_id,
        dataset_id="",
        variables={
            duration: {"role": "duration"},
            event: {"role": "event"},
            **({group: {"role": "group"}} if group else {}),
        },
        sample_size=n_after,
        preprocessing=preprocessing,
        estimates={},
        standard_errors={},
        confidence_intervals={},
        p_values={},
        model_metrics=model_metrics,
        diagnostics=diagnostics,
        warnings=warnings,
        assumptions_checked=KM_SPEC.assumptions,
        generated_code=generated_code,
        execution_log=execution_log,
        software_versions={"lifelines": "installed"},
    )


def plot_survival_curves(
    df: pd.DataFrame,
    duration: str,
    event: str,
    group: str | None = None,
    confidence_level: float = 0.95,
    ax: Any | None = None,
) -> Any:
    """Trace les courbes de survie Kaplan-Meier (T21.1).

    Args:
        df: DataFrame contenant les données.
        duration: Nom de la variable de durée.
        event: Nom de la variable indicatrice d'événement.
        group: Variable de regroupement optionnelle.
        confidence_level: Niveau de confiance des bandes affichées.
        ax: Axe matplotlib existant (optionnel).

    Returns:
        La figure matplotlib créée.
    """
    try:
        import matplotlib.pyplot as plt
        from lifelines import KaplanMeierFitter
    except ImportError as exc:
        raise DependencyMissingError(
            "matplotlib et l'extra 'survival' sont requis pour tracer les courbes. "
            "Installez-les avec : uv add matplotlib; uv add --optional survival lifelines"
        ) from exc

    if group is not None:
        validate_survival_inputs(
            df, duration, event, binary_event=True, extra_columns=[group]
        )
    else:
        validate_survival_inputs(df, duration, event, binary_event=True)

    vars_needed = [duration, event] + ([group] if group else [])
    clean_df = df[vars_needed].dropna()
    if len(clean_df) < KM_SPEC.min_sample_size:
        raise InvalidMethodInputError(
            f"Observations insuffisantes : {len(clean_df)} < {KM_SPEC.min_sample_size}"
        )

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))
    else:
        fig = ax.figure

    kmf = KaplanMeierFitter(alpha=1 - confidence_level)
    if group is None:
        kmf.fit(clean_df[duration], clean_df[event], label="Global")
        kmf.plot_survival_function(ax=ax, ci_show=True)
    else:
        if clean_df[group].nunique() > 10:
            raise InvalidMethodInputError(
                "Trop de groupes pour un graphique lisible (> 10 modalités)."
            )
        for g in clean_df[group].unique():
            mask = clean_df[group] == g
            kmf.fit(
                clean_df.loc[mask, duration],
                clean_df.loc[mask, event],
                label=str(g),
            )
            kmf.plot_survival_function(ax=ax, ci_show=True)

    ax.set_title("Courbes de survie Kaplan-Meier")
    ax.set_xlabel("Temps")
    ax.set_ylabel("Probabilité de survie")
    ax.legend(title=group)
    return fig


def run_logrank_test(
    df: pd.DataFrame,
    duration: str,
    event: str,
    group: str,
) -> AnalysisResult:
    """Exécute un test de log-rank pour comparer la survie entre deux groupes.

    Args:
        df: DataFrame contenant les données.
        duration: Variable de temps.
        event: Variable événement (1/0).
        group: Variable de groupe (exactement 2 modalités).

    Returns:
        AnalysisResult avec statistique de test et p-value.
    """
    try:
        from lifelines.statistics import logrank_test
    except ImportError as exc:
        raise DependencyMissingError(
            "l'extra 'survival' est requis pour le test de log-rank. "
            "Installez-le avec : uv add --optional survival lifelines"
        ) from exc

    validate_survival_inputs(
        df, duration, event, binary_event=True, extra_columns=[group]
    )

    execution_log: list[str] = []
    warnings: list[str] = []

    clean_df = df[[duration, event, group]].dropna()
    n_before = len(df)
    n_after = len(clean_df)
    if n_after < LOGRANK_SPEC.min_sample_size:
        raise InvalidMethodInputError(
            f"Observations insuffisantes : {n_after} < {LOGRANK_SPEC.min_sample_size}"
        )

    preprocessing: list[str] = []
    if n_before != n_after:
        preprocessing.append(f"Suppression de {n_before - n_after} lignes avec NA.")
        execution_log.append(preprocessing[0])

    groups = clean_df[group].unique()
    if len(groups) != 2:
        raise InvalidMethodInputError(
            f"Le test de log-rank nécessite exactement 2 groupes. Trouvé : {len(groups)}"
        )

    group1, group2 = groups
    mask1 = clean_df[group] == group1
    mask2 = clean_df[group] == group2

    # Test de log-rank
    results = logrank_test(
        clean_df.loc[mask1, duration],
        clean_df.loc[mask2, duration],
        clean_df.loc[mask1, event],
        clean_df.loc[mask2, event],
    )

    execution_log.append(f"Groupes comparés: {group1} vs {group2}")
    execution_log.append(
        f"Test de log-rank: chi2={results.test_statistic:.4f}, p={results.p_value:.6f}"
    )

    model_metrics = {
        "method_family": LOGRANK_SPEC.family,
        "n_obs_used": n_after,
        "n_obs_dropped": n_before - n_after,
        "test_statistic": float(results.test_statistic),
        "p_value": float(results.p_value),
        "groups_compared": [str(group1), str(group2)],
    }

    generated_code = _generate_logrank_code({
        "duration": duration,
        "event": event,
        "group": group,
    })
    diagnostics = check_survival_censoring(clean_df, duration, event, group)

    return AnalysisResult(
        method=LOGRANK_SPEC.method_id,
        dataset_id="",
        variables={
            duration: {"role": "duration"},
            event: {"role": "event"},
            group: {"role": "group"},
        },
        sample_size=n_after,
        preprocessing=preprocessing,
        estimates={"test_statistic": float(results.test_statistic)},
        standard_errors={},
        confidence_intervals={},
        p_values={"overall": float(results.p_value)},
        model_metrics=model_metrics,
        diagnostics=diagnostics,
        warnings=warnings,
        assumptions_checked=LOGRANK_SPEC.assumptions,
        generated_code=generated_code,
        execution_log=execution_log,
        software_versions={"lifelines": "installed"},
    )


# Enregistrement
register_method(KM_SPEC, run_kaplan_meier)
register_method(LOGRANK_SPEC, run_logrank_test)
register_codegen(KM_SPEC.method_id, _generate_km_code)
register_codegen(LOGRANK_SPEC.method_id, _generate_logrank_code)
