"""Variables instrumentales (Phase 22 T22.9).

Implémentations via ``linearmodels.iv`` :
- 2SLS
- LIML
- GMM

Diagnostics : première étape (F), Sargan/Hansen, Wu-Hausman (quand disponible).
Alerte WEAK_INSTRUMENT si F de première étape < 10 (Stock & Yogo, 2005).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from app.diagnostics.models import DiagnosticFinding, Severity
from app.errors import DependencyMissingError, InvalidMethodInputError
from app.results.codegen import register_codegen
from app.results.models import AnalysisResult
from app.statistics.registry import MethodSpec, register_method

WEAK_INSTRUMENT_F_THRESHOLD = 10.0  # Stock & Yogo (2005), règle pratique


def _spec(method_id: str, label: str, ref: str) -> MethodSpec:
    return MethodSpec(
        method_id=method_id,
        label_fr=label,
        family="econometrics",
        engine="python",
        outcome_types=["continuous"],
        predictor_types=["continuous", "binary"],
        min_sample_size=10,
        assumptions=[
            "Instruments pertinents et exogènes",
            "Pas de multicolinéarité parfaite",
            "Identification suffisante (au moins autant d'instruments que d'endogènes)",
        ],
        reference_impl=ref,
        r_reference="AER::ivreg",
        phase=22,
        extra="econometrics",
        default_params={"cov_type": "robust", "add_constant": True},
    )


IV_2SLS_SPEC = _spec("iv_2sls", "Variables instrumentales (2SLS)", "linearmodels.iv.IV2SLS")
IV_LIML_SPEC = _spec("iv_liml", "Variables instrumentales (LIML)", "linearmodels.iv.IVLIML")
IV_GMM_SPEC = _spec("iv_gmm", "Variables instrumentales (GMM)", "linearmodels.iv.IVGMM")


def _as_str_list(value: Any, name: str, *, allow_empty: bool = False) -> list[str]:
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        raise InvalidMethodInputError(f"Le paramètre '{name}' doit être une chaîne ou une liste de chaînes.")
    out: list[str] = []
    for v in items:
        if not isinstance(v, str) or not v:
            raise InvalidMethodInputError(f"Le paramètre '{name}' contient un nom de colonne invalide.")
        out.append(v)
    if not out and not allow_empty:
        raise InvalidMethodInputError(f"Le paramètre '{name}' doit contenir au moins une variable.")
    if len(set(out)) != len(out):
        raise InvalidMethodInputError(f"Le paramètre '{name}' contient des doublons.")
    return out


def _validate_iv_inputs(
    df: pd.DataFrame,
    outcome: str,
    endogenous: list[str] | str,
    instruments: list[str] | str,
    exogenous: list[str] | str | None,
    *,
    add_constant: bool = True,
) -> tuple[pd.DataFrame, str, list[str], list[str], list[str]]:
    if not isinstance(df, pd.DataFrame):
        raise InvalidMethodInputError("Le paramètre 'df' doit être un pandas DataFrame.")
    if not isinstance(outcome, str) or not outcome:
        raise InvalidMethodInputError("Le paramètre 'outcome' doit être une chaîne non vide.")
    endog = _as_str_list(endogenous, "endogenous")
    instr = _as_str_list(instruments, "instruments")
    exog = _as_str_list(exogenous, "exogenous", allow_empty=True) if exogenous is not None else []

    all_vars = [outcome, *endog, *instr, *exog]
    if len(set(all_vars)) != len(all_vars):
        raise InvalidMethodInputError("Les variables outcome/endogenous/instruments/exogenous doivent être distinctes.")
    missing = [c for c in all_vars if c not in df.columns]
    if missing:
        raise InvalidMethodInputError(f"Variables manquantes : {missing}.")

    work = df[all_vars].copy()
    for col in all_vars:
        if not pd.api.types.is_numeric_dtype(work[col]) or pd.api.types.is_bool_dtype(work[col]):
            raise InvalidMethodInputError(f"La variable '{col}' doit être numérique.")

    work = work.dropna(subset=all_vars)
    if len(work) < 10:
        raise InvalidMethodInputError("Pas assez d'observations valides (minimum 10).")
    if len(instr) < len(endog):
        raise InvalidMethodInputError(
            "Le modèle est sous-identifié : il faut au moins autant d'instruments que de variables endogènes."
        )

    if add_constant:
        work["const"] = 1.0
        exog = ["const", *exog]

    return work, outcome, endog, instr, exog


def _fit_iv(
    df: pd.DataFrame,
    outcome: str,
    endogenous: list[str] | str,
    instruments: list[str] | str,
    exogenous: list[str] | str | None,
    model_kind: str,
    *,
    cov_type: str = "robust",
    add_constant: bool = True,
) -> tuple[Any, pd.DataFrame, str, list[str], list[str], list[str]]:
    try:
        from linearmodels.iv import IV2SLS, IVGMM, IVLIML
    except ImportError as exc:
        raise DependencyMissingError("linearmodels", extra="econometrics") from exc

    work, out, endog, instr, exog = _validate_iv_inputs(
        df, outcome, endogenous, instruments, exogenous, add_constant=add_constant
    )
    dep = work[out]
    endog_df = work[endog]
    instr_df = work[instr]
    exog_df = work[exog] if exog else None

    model: Any
    if model_kind == "iv_2sls":
        model = IV2SLS(dep, exog_df, endog_df, instr_df)
    elif model_kind == "iv_liml":
        model = IVLIML(dep, exog_df, endog_df, instr_df)
    elif model_kind == "iv_gmm":
        model = IVGMM(dep, exog_df, endog_df, instr_df)
    else:
        raise InvalidMethodInputError(f"Type de modèle IV inconnu : {model_kind!r}")

    try:
        res = model.fit(cov_type=cov_type, debiased=True)
    except TypeError:
        # some signatures may not accept debiased
        try:
            res = model.fit(cov_type=cov_type)
        except (ValueError, np.linalg.LinAlgError, RuntimeError) as exc:
            raise InvalidMethodInputError(f"Le modèle IV n'a pas pu être estimé : {exc}") from exc
    except (ValueError, np.linalg.LinAlgError, RuntimeError) as exc:
        raise InvalidMethodInputError(f"Le modèle IV n'a pas pu être estimé : {exc}") from exc

    return res, work, out, endog, instr, exog


def _test_to_dict(test_obj: Any) -> dict[str, Any] | None:
    if test_obj is None:
        return None
    try:
        df_val = getattr(test_obj, "df", None)
        df_denom = getattr(test_obj, "df_denom", None)
        if df_denom is not None and df_val is not None:
            df_out: Any = [float(df_val), float(df_denom)]
        elif isinstance(df_val, (tuple, list)):
            df_out = [float(x) for x in df_val]
        else:
            df_out = _finite_or_none(df_val)
        dist_name = getattr(test_obj, "dist_name", None)
        if dist_name:
            dist_str = str(dist_name)
        else:
            dist_str = str(getattr(test_obj, "dist", ""))
        return {
            "name": str(getattr(test_obj, "name", "")),
            "statistic": _finite_or_none(getattr(test_obj, "stat", None)),
            "p_value": _finite_or_none(getattr(test_obj, "pval", None)),
            "df": df_out,
            "distribution": dist_str,
        }
    except (AttributeError, TypeError, ValueError):
        return None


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


def _first_stage_diagnostics(res: Any) -> tuple[dict[str, dict[str, float | None]], list[DiagnosticFinding]]:
    info: dict[str, dict[str, float | None]] = {}
    diagnostics: list[DiagnosticFinding] = []
    try:
        fs = res.first_stage
        diag = fs.diagnostics
    except (AttributeError, TypeError, KeyError):
        return info, diagnostics

    for endog_name in diag.index:
        row = diag.loc[endog_name]
        f_stat = _finite_or_none(row.get("f.stat"))
        pval = _finite_or_none(row.get("f.pval"))
        partial_r2 = _finite_or_none(row.get("partial.rsquared"))
        info[str(endog_name)] = {
            "f_statistic": f_stat,
            "f_pvalue": pval,
            "partial_r_squared": partial_r2,
            "r_squared": _finite_or_none(row.get("rsquared")),
        }
        if f_stat is not None and f_stat < WEAK_INSTRUMENT_F_THRESHOLD:
            diagnostics.append(
                DiagnosticFinding(
                    code="WEAK_INSTRUMENT",
                    severity=Severity.WARNING,
                    message=(
                        f"Instrument(s) faibles pour '{endog_name}' : F de première étape = {f_stat:.4f} < 10 "
                        f"(règle pratique Stock & Yogo, 2005)."
                    ),
                    details={"endogenous": str(endog_name), "f_statistic": f_stat, "threshold": WEAK_INSTRUMENT_F_THRESHOLD},
                )
            )
    return info, diagnostics


def _iv_result(
    *,
    spec: MethodSpec,
    method_name: str,
    res: Any,
    work: pd.DataFrame,
    outcome: str,
    endogenous: list[str],
    instruments: list[str],
    exogenous: list[str],
    cov_type: str,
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

    first_stage, diagnostics = _first_stage_diagnostics(res)

    # Overidentification: Sargan (2SLS/LIML) / Hansen J (GMM)
    sargan = _test_to_dict(getattr(res, "sargan", None))
    j_stat = _test_to_dict(getattr(res, "j_stat", None))
    wooldridge_overid = _test_to_dict(getattr(res, "wooldridge_overid", None))

    # Wu-Hausman / Durbin (endogeneity) when available
    wu_hausman = None
    durbin = None
    try:
        wu_hausman = _test_to_dict(res.wu_hausman())
    except (AttributeError, TypeError, ValueError):
        wu_hausman = None
    try:
        durbin = _test_to_dict(res.durbin())
    except (AttributeError, TypeError, ValueError):
        durbin = None

    n_obs = int(getattr(res, "nobs", len(work)))
    model_metrics: dict[str, Any] = {
        "method_family": spec.family,
        "model": method_name,
        "n_obs_used": n_obs,
        "n_endogenous": len(endogenous),
        "n_instruments": len(instruments),
        "n_exogenous": len([c for c in exogenous if c != "const"]),
        "cov_type": str(getattr(res, "cov_type", cov_type)),
        "r_squared": _finite_or_none(getattr(res, "rsquared", None)),
        "first_stage": first_stage,
        "sargan": sargan,
        "j_stat_hansen": j_stat,
        "wu_hausman": wu_hausman,
        "durbin": durbin,
        "wooldridge_overid": wooldridge_overid,
    }

    execution_log = [
        f"Modèle IV ({method_name}) ajusté sur {n_obs} observations.",
        f"Endogènes: {endogenous} ; instruments: {instruments} ; exogènes: {[c for c in exogenous if c != 'const']}.",
    ]
    for name, info in first_stage.items():
        execution_log.append(
            f"Première étape {name}: F={info.get('f_statistic')}, partial R2={info.get('partial_r_squared')}"
        )

    return AnalysisResult(
        method=spec.method_id,
        dataset_id="",
        variables={
            outcome: {"role": "outcome"},
            **{c: {"role": "endogenous"} for c in endogenous},
            **{c: {"role": "instrument"} for c in instruments},
            **{c: {"role": "exogenous"} for c in exogenous if c != "const"},
        },
        sample_size=n_obs,
        preprocessing=[],
        estimates=estimates,
        standard_errors=std_errors,
        confidence_intervals=ci,
        p_values=pvals,
        model_metrics=model_metrics,
        diagnostics=diagnostics,
        warnings=[],
        assumptions_checked=list(spec.assumptions),
        generated_code=_generate_iv_code(
            {
                "model": method_name,
                "outcome": outcome,
                "endogenous": endogenous,
                "instruments": instruments,
                "exogenous": [c for c in exogenous if c != "_const"],
                "cov_type": str(getattr(res, "cov_type", cov_type)),
            }
        ),
        execution_log=execution_log,
        software_versions={"linearmodels": _lm_version(), "pandas": pd.__version__, "numpy": np.__version__},
    )


def _generate_iv_code(params: dict[str, Any]) -> str:
    model = str(params.get("model", "iv_2sls"))
    outcome = str(params.get("outcome", "y"))
    endogenous = list(params.get("endogenous", ["x"]))
    instruments = list(params.get("instruments", ["z"]))
    exogenous = list(params.get("exogenous", []))
    cov_type = str(params.get("cov_type", "robust"))
    cls = {"iv_2sls": "IV2SLS", "iv_liml": "IVLIML", "iv_gmm": "IVGMM"}.get(model, "IV2SLS")
    return f'''import pandas as pd
from linearmodels.iv import {cls}

df = pd.read_csv("donnees.csv")
cols = {[outcome] + endogenous + instruments + exogenous!r}
df = df.dropna(subset=cols)
df["const"] = 1.0
exog_cols = ["const"] + {exogenous!r}
res = {cls}(df[{outcome!r}], df[exog_cols], df[{endogenous!r}], df[{instruments!r}]).fit(cov_type={cov_type!r})
print(res)
print("First stage:\\n", res.first_stage)
try:
    print("Wu-Hausman:", res.wu_hausman())
except Exception:
    pass
try:
    print("Sargan:", res.sargan)
except Exception:
    print("Hansen J:", res.j_stat)
'''


def run_iv_2sls(
    df: pd.DataFrame,
    outcome: str,
    endogenous: list[str] | str,
    instruments: list[str] | str,
    exogenous: list[str] | str | None = None,
    *,
    cov_type: str = "robust",
    add_constant: bool = True,
) -> AnalysisResult:
    """Estime un modèle IV par 2SLS."""
    res, work, out, endog, instr, exog = _fit_iv(
        df, outcome, endogenous, instruments, exogenous, "iv_2sls", cov_type=cov_type, add_constant=add_constant
    )
    return _iv_result(spec=IV_2SLS_SPEC, method_name="iv_2sls", res=res, work=work, outcome=out, endogenous=endog, instruments=instr, exogenous=exog, cov_type=cov_type)


def run_iv_liml(
    df: pd.DataFrame,
    outcome: str,
    endogenous: list[str] | str,
    instruments: list[str] | str,
    exogenous: list[str] | str | None = None,
    *,
    cov_type: str = "robust",
    add_constant: bool = True,
) -> AnalysisResult:
    """Estime un modèle IV par LIML."""
    res, work, out, endog, instr, exog = _fit_iv(
        df, outcome, endogenous, instruments, exogenous, "iv_liml", cov_type=cov_type, add_constant=add_constant
    )
    return _iv_result(spec=IV_LIML_SPEC, method_name="iv_liml", res=res, work=work, outcome=out, endogenous=endog, instruments=instr, exogenous=exog, cov_type=cov_type)


def run_iv_gmm(
    df: pd.DataFrame,
    outcome: str,
    endogenous: list[str] | str,
    instruments: list[str] | str,
    exogenous: list[str] | str | None = None,
    *,
    cov_type: str = "robust",
    add_constant: bool = True,
) -> AnalysisResult:
    """Estime un modèle IV par GMM."""
    res, work, out, endog, instr, exog = _fit_iv(
        df, outcome, endogenous, instruments, exogenous, "iv_gmm", cov_type=cov_type, add_constant=add_constant
    )
    return _iv_result(spec=IV_GMM_SPEC, method_name="iv_gmm", res=res, work=work, outcome=out, endogenous=endog, instruments=instr, exogenous=exog, cov_type=cov_type)


register_method(IV_2SLS_SPEC, run_iv_2sls)
register_codegen(IV_2SLS_SPEC.method_id, _generate_iv_code)
register_method(IV_LIML_SPEC, run_iv_liml)
register_codegen(IV_LIML_SPEC.method_id, _generate_iv_code)
register_method(IV_GMM_SPEC, run_iv_gmm)
register_codegen(IV_GMM_SPEC.method_id, _generate_iv_code)
