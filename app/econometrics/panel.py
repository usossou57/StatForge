"""Modèles de panel (Phase 22 T22.8).

Implémentations via ``linearmodels`` :
- effets fixes (within)
- effets aléatoires
- premières différences
- test de Hausman (calculé à partir des deux estimations ; exception documentée
  car linearmodels ne fournit pas de Hausman natif)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from app.errors import DependencyMissingError, InvalidMethodInputError
from app.results.codegen import register_codegen
from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, register_method

PANEL_FE_SPEC = MethodSpec(
    method_id="panel_fixed_effects",
    label_fr="Panel à effets fixes (within)",
    family="econometrics",
    engine="python",
    outcome_types=["continuous"],
    predictor_types=["continuous", "binary"],
    min_sample_size=10,
    assumptions=[
        "Données de panel (entité, temps)",
        "Pas de multicolinéarité parfaite entre prédicteurs",
        "Exogénéité stricte conditionnelle aux effets fixes",
    ],
    reference_impl="linearmodels.panel.PanelOLS",
    r_reference="plm::plm",
    phase=22,
    extra="econometrics",
    default_params={"cov_type": "unadjusted", "cluster_entity": False},
)

PANEL_RE_SPEC = MethodSpec(
    method_id="panel_random_effects",
    label_fr="Panel à effets aléatoires",
    family="econometrics",
    engine="python",
    outcome_types=["continuous"],
    predictor_types=["continuous", "binary"],
    min_sample_size=10,
    assumptions=[
        "Données de panel (entité, temps)",
        "Effets individuels non corrélés aux prédicteurs (hypothèse Hausman)",
    ],
    reference_impl="linearmodels.panel.RandomEffects",
    r_reference="plm::plm",
    phase=22,
    extra="econometrics",
    default_params={"cov_type": "unadjusted", "cluster_entity": False},
)

PANEL_FD_SPEC = MethodSpec(
    method_id="first_difference",
    label_fr="Panel en premières différences",
    family="econometrics",
    engine="python",
    outcome_types=["continuous"],
    predictor_types=["continuous", "binary"],
    min_sample_size=10,
    assumptions=[
        "Données de panel (entité, temps)",
        "Variation temporelle suffisante après différenciation",
    ],
    reference_impl="linearmodels.panel.FirstDifferenceOLS",
    r_reference="plm::plm",
    phase=22,
    extra="econometrics",
    default_params={"cov_type": "unadjusted", "cluster_entity": False},
)

HAUSMAN_SPEC = MethodSpec(
    method_id="hausman_test",
    label_fr="Test de Hausman (effets fixes vs aléatoires)",
    family="econometrics",
    engine="python",
    outcome_types=["continuous"],
    predictor_types=["continuous", "binary"],
    min_sample_size=10,
    assumptions=[
        "Les deux modèles (FE et RE) sont estimables sur le même échantillon",
        "La matrice de variance de la différence est définie positive",
    ],
    reference_impl="Hausman formula from FE/RE estimates (documented exception)",
    r_reference="plm::phtest",
    phase=22,
    extra="econometrics",
    default_params={},
)


def _validate_panel_inputs(
    df: pd.DataFrame,
    entity: str,
    time: str,
    outcome: str,
    predictors: list[str] | tuple[str, ...],
) -> tuple[pd.DataFrame, list[str]]:
    if not isinstance(df, pd.DataFrame):
        raise InvalidMethodInputError("Le paramètre 'df' doit être un pandas DataFrame.")
    if not isinstance(entity, str) or not entity:
        raise InvalidMethodInputError("Le paramètre 'entity' doit être une chaîne non vide.")
    if not isinstance(time, str) or not time:
        raise InvalidMethodInputError("Le paramètre 'time' doit être une chaîne non vide.")
    if not isinstance(outcome, str) or not outcome:
        raise InvalidMethodInputError("Le paramètre 'outcome' doit être une chaîne non vide.")
    if not isinstance(predictors, (list, tuple)) or len(predictors) == 0:
        raise InvalidMethodInputError("Le paramètre 'predictors' doit contenir au moins une variable.")
    preds: list[str] = []
    for p in predictors:
        if not isinstance(p, str) or not p:
            raise InvalidMethodInputError("Les prédicteurs doivent être des noms de colonnes non vides.")
        preds.append(p)
    if len(set(preds)) != len(preds):
        raise InvalidMethodInputError("Les prédicteurs doivent être uniques.")
    if outcome in preds:
        raise InvalidMethodInputError("La variable outcome ne peut pas être un prédicteur.")
    if entity in preds or time in preds or entity == outcome or time == outcome or entity == time:
        raise InvalidMethodInputError("Les colonnes entity/time/outcome/predictors doivent être distinctes.")

    required = [entity, time, outcome, *preds]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise InvalidMethodInputError(f"Variables manquantes : {missing}.")

    work = df[required].copy()
    for col in [outcome, *preds]:
        if not pd.api.types.is_numeric_dtype(work[col]) or pd.api.types.is_bool_dtype(work[col]):
            raise InvalidMethodInputError(f"La variable '{col}' doit être numérique.")

    n_before = len(work)
    work = work.dropna(subset=required)
    if work.empty:
        raise InvalidMethodInputError("Aucune observation valide après suppression des valeurs manquantes.")

    if work[entity].nunique() < 2:
        raise InvalidMethodInputError("Le panel doit contenir au moins 2 entités.")
    if work[time].nunique() < 2:
        raise InvalidMethodInputError("Le panel doit contenir au moins 2 périodes.")
    dup = work.duplicated(subset=[entity, time])
    if dup.any():
        raise InvalidMethodInputError(
            "Le panel contient des doublons (entity, time). Chaque couple doit être unique."
        )

    work = work.sort_values([entity, time]).set_index([entity, time])
    work.attrs["n_dropped"] = n_before - len(work)
    return work, preds


def _cov_options(cov_type: str, cluster_entity: bool) -> dict[str, Any]:
    if not isinstance(cov_type, str) or not cov_type:
        raise InvalidMethodInputError("Le paramètre 'cov_type' doit être une chaîne non vide.")
    cov = cov_type.strip().lower()
    allowed = {"unadjusted", "robust", "clustered"}
    if cov not in allowed:
        raise InvalidMethodInputError(
            f"cov_type invalide : {cov_type!r}. Valeurs autorisées : {sorted(allowed)}."
        )
    if not isinstance(cluster_entity, bool):
        raise InvalidMethodInputError("Le paramètre 'cluster_entity' doit être booléen.")
    if cluster_entity:
        return {"cov_type": "clustered", "cluster_entity": True}
    if cov == "clustered":
        return {"cov_type": "clustered", "cluster_entity": True}
    return {"cov_type": cov}


def _fit_panel_model(
    df: pd.DataFrame,
    entity: str,
    time: str,
    outcome: str,
    predictors: list[str] | tuple[str, ...],
    model_kind: str,
    cov_type: str = "unadjusted",
    cluster_entity: bool = False,
) -> tuple[Any, pd.DataFrame, list[str], dict[str, Any]]:
    try:
        from linearmodels.panel import FirstDifferenceOLS, PanelOLS, RandomEffects
    except ImportError as exc:
        raise DependencyMissingError("linearmodels", extra="econometrics") from exc

    panel_df, preds = _validate_panel_inputs(df, entity, time, outcome, predictors)
    y = panel_df[outcome]
    x = panel_df[preds]
    cov_opts = _cov_options(cov_type, cluster_entity)

    model: Any
    if model_kind == "fixed_effects":
        model = PanelOLS(y, x, entity_effects=True)
    elif model_kind == "random_effects":
        model = RandomEffects(y, x)
    elif model_kind == "first_difference":
        model = FirstDifferenceOLS(y, x)
    else:
        raise InvalidMethodInputError(f"Type de modèle panel inconnu : {model_kind!r}")

    try:
        res = model.fit(**cov_opts)
    except (ValueError, np.linalg.LinAlgError, RuntimeError) as exc:
        raise InvalidMethodInputError(
            f"Le modèle panel n'a pas pu être estimé : {exc}"
        ) from exc
    return res, panel_df, preds, cov_opts


def _panel_result(
    *,
    spec: MethodSpec,
    method_name: str,
    res: Any,
    panel_df: pd.DataFrame,
    entity: str,
    time: str,
    outcome: str,
    predictors: list[str],
    cov_opts: dict[str, Any],
) -> AnalysisResult:
    params = res.params
    bse = res.std_errors
    pvalues = res.pvalues
    conf = res.conf_int()

    estimates = {str(k): float(v) for k, v in params.items() if math.isfinite(float(v))}
    std_errors = {str(k): float(v) for k, v in bse.items() if math.isfinite(float(v))}
    pvals = {str(k): float(v) for k, v in pvalues.items() if math.isfinite(float(v))}
    ci: dict[str, tuple[float, float]] = {}
    for k in conf.index:
        lo = float(conf.loc[k].iloc[0])
        hi = float(conf.loc[k].iloc[1])
        if math.isfinite(lo) and math.isfinite(hi):
            ci[str(k)] = (lo, hi)

    n_obs = int(getattr(res, "nobs", len(panel_df)))
    n_entities = int(panel_df.index.get_level_values(0).nunique())
    n_periods = int(panel_df.index.get_level_values(1).nunique())

    model_metrics: dict[str, Any] = {
        "method_family": spec.family,
        "model": method_name,
        "n_obs_used": n_obs,
        "n_entities": n_entities,
        "n_periods": n_periods,
        "n_parameters": len(estimates),
        "cov_type": str(getattr(res, "cov_type", cov_opts.get("cov_type", "unadjusted"))),
        "cluster_entity": bool(cov_opts.get("cluster_entity", False)),
        "r_squared": _finite_or_none(getattr(res, "rsquared", None)),
        "r_squared_within": _finite_or_none(getattr(res, "rsquared_within", None)),
        "r_squared_between": _finite_or_none(getattr(res, "rsquared_between", None)),
        "r_squared_overall": _finite_or_none(getattr(res, "rsquared_overall", None)),
        "log_likelihood": _finite_or_none(getattr(res, "loglik", None)),
        "f_statistic": _finite_or_none(getattr(getattr(res, "f_statistic", None), "stat", None)),
        "f_pvalue": _finite_or_none(getattr(getattr(res, "f_statistic", None), "pval", None)),
    }

    execution_log = [
        f"Panel préparé : {n_obs} observations, {n_entities} entités, {n_periods} périodes.",
        f"Modèle {method_name} ajusté (cov_type={model_metrics['cov_type']}, cluster_entity={model_metrics['cluster_entity']}).",
    ]

    return AnalysisResult(
        method=spec.method_id,
        dataset_id="",
        variables={
            entity: {"role": "entity"},
            time: {"role": "time"},
            outcome: {"role": "outcome"},
            **{p: {"role": "predictor"} for p in predictors},
        },
        sample_size=n_obs,
        preprocessing=[],
        estimates=estimates,
        standard_errors=std_errors,
        confidence_intervals=ci,
        p_values=pvals,
        model_metrics=model_metrics,
        diagnostics=[],
        warnings=[],
        assumptions_checked=list(spec.assumptions),
        generated_code=_generate_panel_code(
            {
                "model": method_name,
                "entity": entity,
                "time": time,
                "outcome": outcome,
                "predictors": predictors,
                "cov_type": cov_opts.get("cov_type", "unadjusted"),
                "cluster_entity": bool(cov_opts.get("cluster_entity", False)),
            }
        ),
        execution_log=execution_log,
        software_versions={"linearmodels": _lm_version(), "pandas": pd.__version__, "numpy": np.__version__},
    )


def _finite_or_none(value: Any) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _lm_version() -> str:
    try:
        import linearmodels

        return str(getattr(linearmodels, "__version__", "unknown"))
    except (ImportError, AttributeError):
        return "unknown"


def _generate_panel_code(params: dict[str, Any]) -> str:
    model = str(params.get("model", "fixed_effects"))
    entity = str(params.get("entity", "entity"))
    time = str(params.get("time", "time"))
    outcome = str(params.get("outcome", "y"))
    predictors = list(params.get("predictors", ["x"]))
    cov_type = str(params.get("cov_type", "unadjusted"))
    cluster_entity = bool(params.get("cluster_entity", False))
    if model == "fixed_effects":
        model_line = "model = PanelOLS(y, x, entity_effects=True)"
        import_line = "from linearmodels.panel import PanelOLS"
    elif model == "random_effects":
        model_line = "model = RandomEffects(y, x)"
        import_line = "from linearmodels.panel import RandomEffects"
    else:
        model_line = "model = FirstDifferenceOLS(y, x)"
        import_line = "from linearmodels.panel import FirstDifferenceOLS"
    fit_kwargs = "{'cov_type': 'clustered', 'cluster_entity': True}" if cluster_entity else repr({"cov_type": cov_type})
    return f'''import pandas as pd
{import_line}

df = pd.read_csv("donnees.csv")
df = df.dropna(subset={[entity, time, outcome] + predictors!r}).sort_values([{entity!r}, {time!r}])
df = df.set_index([{entity!r}, {time!r}])
y = df[{outcome!r}]
x = df[{predictors!r}]
{model_line}
res = model.fit(**{fit_kwargs})
print(res)
'''


def run_panel_fixed_effects(
    df: pd.DataFrame,
    entity: str,
    time: str,
    outcome: str,
    predictors: list[str],
    cov_type: str = "unadjusted",
    cluster_entity: bool = False,
) -> AnalysisResult:
    """Estime un modèle panel à effets fixes (within)."""
    res, panel_df, preds, cov_opts = _fit_panel_model(
        df, entity, time, outcome, predictors, "fixed_effects", cov_type, cluster_entity
    )
    return _panel_result(
        spec=PANEL_FE_SPEC,
        method_name="fixed_effects",
        res=res,
        panel_df=panel_df,
        entity=entity,
        time=time,
        outcome=outcome,
        predictors=preds,
        cov_opts=cov_opts,
    )


def run_panel_random_effects(
    df: pd.DataFrame,
    entity: str,
    time: str,
    outcome: str,
    predictors: list[str],
    cov_type: str = "unadjusted",
    cluster_entity: bool = False,
) -> AnalysisResult:
    """Estime un modèle panel à effets aléatoires."""
    res, panel_df, preds, cov_opts = _fit_panel_model(
        df, entity, time, outcome, predictors, "random_effects", cov_type, cluster_entity
    )
    return _panel_result(
        spec=PANEL_RE_SPEC,
        method_name="random_effects",
        res=res,
        panel_df=panel_df,
        entity=entity,
        time=time,
        outcome=outcome,
        predictors=preds,
        cov_opts=cov_opts,
    )


def run_first_difference(
    df: pd.DataFrame,
    entity: str,
    time: str,
    outcome: str,
    predictors: list[str],
    cov_type: str = "unadjusted",
    cluster_entity: bool = False,
) -> AnalysisResult:
    """Estime un modèle panel en premières différences."""
    res, panel_df, preds, cov_opts = _fit_panel_model(
        df, entity, time, outcome, predictors, "first_difference", cov_type, cluster_entity
    )
    return _panel_result(
        spec=PANEL_FD_SPEC,
        method_name="first_difference",
        res=res,
        panel_df=panel_df,
        entity=entity,
        time=time,
        outcome=outcome,
        predictors=preds,
        cov_opts=cov_opts,
    )


def run_hausman_test(
    df: pd.DataFrame,
    entity: str,
    time: str,
    outcome: str,
    predictors: list[str],
) -> AnalysisResult:
    """Test de Hausman FE vs RE.

    Exception documentée (T22.8 / règle T7) : linearmodels ne fournit pas de
    test de Hausman natif. La statistique est calculée à partir des estimations
    FE/RE :
        H = (b_fe - b_re)' [Var(b_fe) - Var(b_re)]^{-1} (b_fe - b_re)
    sous H0 : RE cohérent/efficient. Référence de validation : plm::phtest.
    """
    fe_res, panel_df, preds, _ = _fit_panel_model(
        df, entity, time, outcome, predictors, "fixed_effects", "unadjusted", False
    )
    re_res, _, _, _ = _fit_panel_model(
        df, entity, time, outcome, predictors, "random_effects", "unadjusted", False
    )

    common = [p for p in preds if p in fe_res.params.index and p in re_res.params.index]
    if not common:
        raise InvalidMethodInputError(
            "Aucun coefficient commun entre FE et RE pour le test de Hausman."
        )

    b_fe = np.asarray(fe_res.params.loc[common], dtype=float)
    b_re = np.asarray(re_res.params.loc[common], dtype=float)
    v_fe = np.asarray(fe_res.cov.loc[common, common], dtype=float)
    v_re = np.asarray(re_res.cov.loc[common, common], dtype=float)

    diff = b_fe - b_re
    v_diff = v_fe - v_re
    v_diff = (v_diff + v_diff.T) / 2.0

    try:
        inv_v_diff = np.linalg.inv(v_diff)
    except np.linalg.LinAlgError:
        inv_v_diff = np.linalg.pinv(v_diff)

    stat = float(diff.T @ inv_v_diff @ diff)
    if not math.isfinite(stat) or stat < 0:
        stat = float(abs(diff.T @ inv_v_diff @ diff))

    dfree = len(common)
    try:
        from scipy.stats import chi2

        p_value = float(chi2.sf(stat, dfree))
    except (ImportError, ValueError, TypeError):
        p_value = float("nan")

    n_obs = int(getattr(fe_res, "nobs", len(panel_df)))
    n_entities = int(panel_df.index.get_level_values(0).nunique())
    n_periods = int(panel_df.index.get_level_values(1).nunique())

    model_metrics = {
        "method_family": HAUSMAN_SPEC.family,
        "model": "hausman_test",
        "n_obs_used": n_obs,
        "n_entities": n_entities,
        "n_periods": n_periods,
        "df": dfree,
        "statistic": stat,
        "p_value": p_value,
        "common_parameters": common,
        "fe_coefficients": {k: float(fe_res.params[k]) for k in common},
        "re_coefficients": {k: float(re_res.params[k]) for k in common},
    }

    return AnalysisResult(
        method=HAUSMAN_SPEC.method_id,
        dataset_id="",
        variables={
            entity: {"role": "entity"},
            time: {"role": "time"},
            outcome: {"role": "outcome"},
            **{p: {"role": "predictor"} for p in predictors},
        },
        sample_size=n_obs,
        preprocessing=[],
        estimates={"hausman_statistic": stat},
        standard_errors={},
        confidence_intervals={},
        p_values={"hausman_p_value": p_value},
        model_metrics=model_metrics,
        diagnostics=[],
        warnings=[
            "Test de Hausman calculé à partir des estimations FE/RE (exception documentée T22.8 : linearmodels ne fournit pas ce test)."
        ],
        assumptions_checked=list(HAUSMAN_SPEC.assumptions),
        generated_code=_generate_hausman_code(
            {"entity": entity, "time": time, "outcome": outcome, "predictors": preds}
        ),
        execution_log=[
            f"Panel préparé : {n_obs} observations, {n_entities} entités, {n_periods} périodes.",
            "Modèles FE et RE estimés (covariance non robuste) pour le test de Hausman.",
            f"Statistique de Hausman={stat:.6f}, ddl={dfree}, p-value={p_value:.6f}.",
        ],
        software_versions={"linearmodels": _lm_version(), "pandas": pd.__version__, "numpy": np.__version__},
    )


def _generate_hausman_code(params: dict[str, Any]) -> str:
    entity = str(params.get("entity", "entity"))
    time = str(params.get("time", "time"))
    outcome = str(params.get("outcome", "y"))
    predictors = list(params.get("predictors", ["x"]))
    return f'''import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS, RandomEffects
from scipy.stats import chi2

df = pd.read_csv("donnees.csv")
df = df.dropna(subset={[entity, time, outcome] + predictors!r}).sort_values([{entity!r}, {time!r}])
df = df.set_index([{entity!r}, {time!r}])
y = df[{outcome!r}]
x = df[{predictors!r}]
fe = PanelOLS(y, x, entity_effects=True).fit()
re = RandomEffects(y, x).fit()
common = [c for c in x.columns if c in fe.params.index and c in re.params.index]
b_fe = fe.params[common].to_numpy(); b_re = re.params[common].to_numpy()
v_diff = fe.cov.loc[common, common].to_numpy() - re.cov.loc[common, common].to_numpy()
v_diff = (v_diff + v_diff.T) / 2
stat = float((b_fe-b_re).T @ np.linalg.pinv(v_diff) @ (b_fe-b_re))
p = float(chi2.sf(stat, len(common)))
print("Hausman:", stat, "ddl=", len(common), "p=", p)
'''


register_method(PANEL_FE_SPEC, run_panel_fixed_effects)
register_codegen(PANEL_FE_SPEC.method_id, _generate_panel_code)
register_method(PANEL_RE_SPEC, run_panel_random_effects)
register_codegen(PANEL_RE_SPEC.method_id, _generate_panel_code)
register_method(PANEL_FD_SPEC, run_first_difference)
register_codegen(PANEL_FD_SPEC.method_id, _generate_panel_code)
register_method(HAUSMAN_SPEC, run_hausman_test)
register_codegen(HAUSMAN_SPEC.method_id, _generate_hausman_code)
