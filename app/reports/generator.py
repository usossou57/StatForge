"""Génération de rapports (HTML/Markdown) et de graphiques pour les analyses.

Ce module produit des rapports structurés et des visualisations à partir
des objets AnalysisResult.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import pandas as pd
from jinja2 import Environment, FileSystemLoader

from app.data.models import DataDictionary
from app.errors import InvalidMethodInputError

if TYPE_CHECKING:
    import matplotlib.figure

    from app.results.models import AnalysisResult


# Chemin vers les templates Jinja2
_TEMPLATES_DIR = Path(__file__).parent / "templates"


def generate_report(result: AnalysisResult, output_format: str = "html") -> str:
    """Génère un rapport d'analyse au format demandé.

    Args:
        result: Objet AnalysisResult contenant les résultats de l'analyse.
        output_format: Format de sortie, 'html' ou 'markdown'. Défaut 'html'.

    Returns:
        Chaîne de caractères contenant le rapport complet au format demandé.

    Raises:
        ValueError: Si output_format n'est pas 'html' ou 'markdown'.
    """
    if output_format not in ("html", "markdown"):
        raise ValueError(
            f"Format '{output_format}' non supporté. "
            "Formats disponibles : 'html', 'markdown'."
        )

    if output_format == "html":
        return _generate_html_report(result)
    else:
        return _generate_markdown_report(result)


def _generate_html_report(result: AnalysisResult) -> str:
    """Génère un rapport HTML via Jinja2.

    Args:
        result: Objet AnalysisResult.

    Returns:
        Chaîne HTML complète.
    """
    env = Environment(
        loader=FileSystemLoader(_TEMPLATES_DIR),
        autoescape=True,
    )
    template = env.get_template("report.html.j2")

    # Préparation des données pour le template
    coefficients_data = _prepare_coefficients_table(result)
    diagnostics_data = [
        {
            "code": d.code,
            "severity": d.severity.value,
            "message": d.message,
            "details": d.details,
        }
        for d in result.diagnostics
    ]

    return template.render(
        method=result.method,
        dataset_id=result.dataset_id,
        sample_size=result.sample_size,
        variables=result.variables,
        preprocessing=result.preprocessing,
        coefficients=coefficients_data,
        model_metrics=result.model_metrics,
        diagnostics=diagnostics_data,
        warnings=result.warnings,
        assumptions_checked=result.assumptions_checked,
        generated_code=result.generated_code,
        software_versions=result.software_versions,
        created_at=result.created_at.strftime("%Y-%m-%d %H:%M:%S UTC"),
    )


def _generate_markdown_report(result: AnalysisResult) -> str:
    """Génère un rapport Markdown.

    Args:
        result: Objet AnalysisResult.

    Returns:
        Chaîne Markdown complète.
    """
    lines = [
        f"# Rapport d'analyse — {result.method}",
        "",
        f"**Dataset :** {result.dataset_id}",
        f"**Taille d'échantillon :** {result.sample_size}",
        f"**Date :** {result.created_at.strftime('%Y-%m-%d %H:%M:%S UTC')}",
        "",
        "## Variables",
        "",
    ]

    # Variables
    for var_name, var_info in result.variables.items():
        if isinstance(var_info, dict):
            role = var_info.get("role", "N/A")
        elif isinstance(var_info, str):
            role = var_info
        else:
            role = "N/A"
        lines.append(f"- **{var_name}** : {role}")
    lines.append("")

    # Prétraitement
    if result.preprocessing:
        lines.append("## Prétraitement")
        lines.append("")
        for step in result.preprocessing:
            lines.append(f"- {step}")
        lines.append("")

    # Tableau des coefficients
    coefficients_data = _prepare_coefficients_table(result)
    if coefficients_data:
        lines.extend(
            [
                "## Coefficients",
                "",
                "| Variable | Estimate | SE | IC 95% | p-value |",
                "|----------|----------|----|----|---------|",
            ]
        )
        for coef in coefficients_data:
            lines.append(
                f"| {coef['name']} | {coef.get('estimate_fmt', coef['estimate'])} | "
                f"{coef.get('se_fmt', coef['se'])} | "
                f"[{coef.get('ci_lower_fmt', coef['ci_lower'])}, {coef.get('ci_upper_fmt', coef['ci_upper'])}] | "
                f"{coef.get('p_value_fmt', coef['p_value'])} |"
            )
        lines.append("")

    # Métriques du modèle
    if result.model_metrics:
        lines.append("## Métriques du modèle")
        lines.append("")
        for metric, value in result.model_metrics.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                lines.append(f"- **{metric}** : {value:.4f}")
            elif isinstance(value, dict):
                lines.append(f"- **{metric}** :")
                for k, v in value.items():
                    lines.append(f"  - {k}: {v}")
            else:
                lines.append(f"- **{metric}** : {value}")
        lines.append("")

    # Diagnostics
    if result.diagnostics:
        lines.append("## Diagnostics")
        lines.append("")
        for diag in result.diagnostics:
            lines.append(f"- **[{diag.severity.value}]** {diag.code} : {diag.message}")
        lines.append("")

    # Warnings
    if result.warnings:
        lines.append("## Avertissements")
        lines.append("")
        for warning in result.warnings:
            lines.append(f"- {warning}")
        lines.append("")

    # Hypothèses vérifiées
    if result.assumptions_checked:
        lines.append("## Hypothèses vérifiées")
        lines.append("")
        for assumption in result.assumptions_checked:
            lines.append(f"- {assumption}")
        lines.append("")

    # Code reproductible
    lines.extend(
        [
            "## Code reproductible",
            "",
            "```python",
            result.generated_code,
            "```",
            "",
        ]
    )

    # Versions logicielles
    lines.append("## Versions logicielles")
    lines.append("")
    for software, version in result.software_versions.items():
        lines.append(f"- **{software}** : {version}")
    lines.append("")

    return "\n".join(lines)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _fmt_num(value: Any, fmt: str) -> str:
    if _is_number(value):
        return format(float(value), fmt)
    if isinstance(value, dict):
        return "[matrice]"
    return str(value)


def _prepare_coefficients_table(result: AnalysisResult) -> list[dict]:
    """Prépare les données pour le tableau des coefficients.

    Args:
        result: Objet AnalysisResult.

    Returns:
        Liste de dictionnaires avec les données des coefficients.
    """
    coefficients = []
    for var_name in result.estimates:
        estimate = result.estimates[var_name]
        se = result.standard_errors.get(var_name, 0.0)
        p_value = result.p_values.get(var_name, 1.0)

        # Intervalles de confiance
        ci = result.confidence_intervals.get(var_name, (0.0, 0.0))
        if isinstance(ci, (list, tuple)) and len(ci) == 2:
            ci_lower, ci_upper = ci
        else:
            ci_lower, ci_upper = 0.0, 0.0

        coefficients.append(
            {
                "name": var_name,
                "estimate": estimate,
                "se": se,
                "ci_lower": ci_lower,
                "ci_upper": ci_upper,
                "p_value": p_value,
                "estimate_fmt": _fmt_num(estimate, ".4f"),
                "se_fmt": _fmt_num(se, ".4f"),
                "ci_lower_fmt": _fmt_num(ci_lower, ".4f"),
                "ci_upper_fmt": _fmt_num(ci_upper, ".4f"),
                "p_value_fmt": _fmt_num(p_value, ".4e"),
                "is_scalar": all(_is_number(v) for v in (estimate, se, ci_lower, ci_upper, p_value)),
            }
        )
        # end loop
    return coefficients

    return coefficients


def generate_plot(result: AnalysisResult, kind: str) -> matplotlib.figure.Figure:
    """Génère un graphique d'analyse.

    Args:
        result: Objet AnalysisResult contenant les résultats.
        kind: Type de graphique, 'coefficients' (forest plot) ou 'residuals'.

    Returns:
        Objet matplotlib.figure.Figure contenant le graphique.

    Raises:
        ValueError: Si kind n'est pas supporté.
        NotImplementedError: Si le type de graphique n'est pas encore implémenté.
    """
    if kind == "coefficients":
        return _generate_coefficients_plot(result)
    elif kind == "residuals":
        raise NotImplementedError(
            "Le graphique de résidus n'est pas encore implémenté. "
            "Types disponibles : 'coefficients'."
        )
    else:
        raise ValueError(
            f"Type de graphique '{kind}' non supporté. "
            "Types disponibles : 'coefficients'."
        )


def _generate_coefficients_plot(result: AnalysisResult) -> matplotlib.figure.Figure:
    """Génère un forest plot des coefficients avec intervalles de confiance.

    Args:
        result: Objet AnalysisResult.

    Returns:
        Figure matplotlib avec le forest plot.
    """
    coefficients_data = _prepare_coefficients_table(result)

    if not coefficients_data:
        # Si pas de coefficients, retourne une figure vide avec message
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(
            0.5,
            0.5,
            "Aucun coefficient disponible pour ce type d'analyse",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=12,
        )
        ax.set_axis_off()
        return fig

    # Préparation des données
    names = [c["name"] for c in coefficients_data]
    estimates = [c["estimate"] for c in coefficients_data]
    ci_lowers = [c["ci_lower"] for c in coefficients_data]
    ci_uppers = [c["ci_upper"] for c in coefficients_data]

    # Calcul des erreurs (distance entre estimate et bornes IC)
    xerr_lower = [est - ci_low for est, ci_low in zip(estimates, ci_lowers)]
    xerr_upper = [ci_up - est for est, ci_up in zip(estimates, ci_uppers)]

    # Création de la figure
    fig, ax = plt.subplots(figsize=(10, max(6, len(names) * 0.5)))

    y_pos = range(len(names))

    # Forest plot
    ax.errorbar(
        estimates,
        y_pos,
        xerr=[xerr_lower, xerr_upper],
        fmt="o",
        color="black",
        ecolor="gray",
        capsize=5,
        markersize=8,
    )

    # Ligne verticale à x=0
    ax.axvline(x=0, color="red", linestyle="--", linewidth=1, alpha=0.7)

    # Configuration des axes
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names)
    ax.set_xlabel("Estimate", fontsize=12)
    ax.set_title(
        f"Coefficients — {result.method}",
        fontsize=14,
        fontweight="bold",
    )
    ax.invert_yaxis()  # Premier coefficient en haut
    ax.grid(axis="x", alpha=0.3, linestyle="--")

    plt.tight_layout()

    return fig


def generate_eda_report(
    df: pd.DataFrame,
    data_dictionary: DataDictionary,
    output_format: str = "html",
) -> str:
    """Génère un rapport EDA (Exploratory Data Analysis) complet."""
    if output_format not in ("html", "markdown"):
        raise ValueError(
            f"Format '{output_format}' non supporté. "
            "Formats disponibles : 'html', 'markdown'."
        )

    # Importation locale pour éviter les dépendances circulaires
    from app.reports.plots_eda import (
        plot_boxplot,
        plot_correlation_heatmap,
        plot_histogram,
    )
    from app.statistics.correlation import run_correlation
    from app.statistics.descriptive import summarize_variables
    from app.statistics.normality_outliers import detect_outliers, run_normality_tests

    # 1. Profil du dataset
    profile = {
        "n_rows": len(df),
        "n_columns": len(df.columns),
        "columns": list(df.columns),
        "dtypes": {col: str(df[col].dtype) for col in df.columns},
    }

    # 2. Taux de manquants
    missing_info = {}
    for col in df.columns:
        n_missing = int(df[col].isna().sum())
        pct_missing = (n_missing / len(df) * 100) if len(df) > 0 else 0.0
        missing_info[col] = {
            "n_missing": n_missing,
            "pct_missing": round(pct_missing, 2),
        }

    # 3. Résumés descriptifs
    numeric_cols = df.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = df.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    summary_result = (
        summarize_variables(df) if (numeric_cols or categorical_cols) else None
    )
    summary_data = (
        summary_result.model_metrics["tables"]["summary"] if summary_result else []
    )

    # 4. Corrélations (uniquement si au moins 2 variables numériques)
    correlation_result = None
    correlation_plot_base64 = None
    if len(numeric_cols) >= 2:
        cols_to_corr = numeric_cols[:10]
        correlation_result = run_correlation(df, cols_to_corr)
        corr_fig = plot_correlation_heatmap(df, cols_to_corr)
        correlation_plot_base64 = _fig_to_base64(corr_fig)

    # 5. Tests de normalité et outliers
    normality_results = []
    outlier_results = []
    for col in numeric_cols[:5]:
        try:
            norm_result = run_normality_tests(df, col)
            normality_results.append(
                {
                    "column": col,
                    "is_normal": norm_result.model_metrics["is_normal"],
                    "p_values": norm_result.p_values,
                }
            )
        except Exception:  # noqa: BLE001, S110
            pass

        try:
            outlier_result = detect_outliers(df, [col], method="iqr")
            outlier_results.append(
                {
                    "column": col,
                    "n_outliers": outlier_result.estimates["n_outliers"],
                }
            )
        except Exception:  # noqa: BLE001, S110
            pass

    # 6. Graphiques (histogrammes)
    histogram_plots = {}
    for col in numeric_cols[:5]:
        try:
            fig = plot_histogram(df, col)
            histogram_plots[col] = _fig_to_base64(fig)
        except Exception:  # noqa: BLE001, S110
            pass

    # 7. Boxplots
    boxplot_plots = {}
    if categorical_cols and numeric_cols:
        for cat_col in categorical_cols[:2]:
            for num_col in numeric_cols[:2]:
                try:
                    fig = plot_boxplot(df, x=cat_col, y=num_col)
                    key = f"{num_col}_by_{cat_col}"
                    boxplot_plots[key] = _fig_to_base64(fig)
                except Exception:  # noqa: BLE001, S110
                    pass

    # Préparation des données pour le template
    eda_data = {
        "dataset_name": data_dictionary.dataset_name,
        "profile": profile,
        "missing_info": missing_info,
        "summary_data": summary_data,
        "correlation_result": correlation_result,
        "correlation_plot": correlation_plot_base64,
        "normality_results": normality_results,
        "outlier_results": outlier_results,
        "histogram_plots": histogram_plots,
        "boxplot_plots": boxplot_plots,
    }

    if output_format == "html":
        return _generate_eda_html_report(eda_data)
    else:
        return _generate_eda_markdown_report(eda_data)


def _fig_to_base64(fig: matplotlib.figure.Figure) -> str:
    """Convertit une figure matplotlib en chaîne base64 (format PNG)."""
    import base64
    import io

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return f"data:image/png;base64,{img_base64}"


def _generate_eda_html_report(eda_data: dict) -> str:
    """Génère un rapport EDA HTML via Jinja2."""
    env = Environment(
        loader=FileSystemLoader(_TEMPLATES_DIR),
        autoescape=True,
    )
    template = env.get_template("eda_report.html.j2")
    return template.render(**eda_data)


def _generate_eda_markdown_report(eda_data: dict) -> str:
    """Génère un rapport EDA Markdown."""
    lines = [
        f"# Rapport EDA — {eda_data['dataset_name']}",
        "",
        "## Profil du dataset",
        "",
        f"- **Nombre de lignes :** {eda_data['profile']['n_rows']}",
        f"- **Nombre de colonnes :** {eda_data['profile']['n_columns']}",
        "",
        "### Types de données",
        "",
    ]

    for col, dtype in eda_data["profile"]["dtypes"].items():
        lines.append(f"- **{col}** : {dtype}")
    lines.append("")

    # Manquants
    lines.extend(
        [
            "## Valeurs manquantes",
            "",
            "| Colonne | Nb manquants | % manquants |",
            "|---------|--------------|-------------|",
        ]
    )
    for col, info in eda_data["missing_info"].items():
        lines.append(f"| {col} | {info['n_missing']} | {info['pct_missing']:.2f}% |")
    lines.append("")

    # Résumé descriptif
    if eda_data["summary_data"]:
        lines.extend(
            [
                "## Résumé descriptif",
                "",
            ]
        )
        for summary in eda_data["summary_data"]:
            lines.append(f"### {summary['variable']}")
            lines.append("")
            for key, value in summary.items():
                if key != "variable":
                    lines.append(f"- **{key}** : {value}")
            lines.append("")

    # Corrélations
    if eda_data["correlation_result"]:
        lines.extend(
            [
                "## Corrélations",
                "",
            ]
        )
        if eda_data["correlation_plot"]:
            lines.append(f"![Heatmap de corrélation]({eda_data['correlation_plot']})")
            lines.append("")

    # Normalité
    if eda_data["normality_results"]:
        lines.extend(
            [
                "## Tests de normalité",
                "",
            ]
        )
        for norm in eda_data["normality_results"]:
            status = "✅ Normale" if norm["is_normal"] else "❌ Non normale"
            lines.append(f"- **{norm['column']}** : {status}")
        lines.append("")

    # Outliers
    if eda_data["outlier_results"]:
        lines.extend(
            [
                "## Détection d'outliers (IQR)",
                "",
            ]
        )
        for outlier in eda_data["outlier_results"]:
            lines.append(
                f"- **{outlier['column']}** : {outlier['n_outliers']} outlier(s)"
            )
        lines.append("")

    # Histogrammes
    if eda_data["histogram_plots"]:
        lines.extend(
            [
                "## Distributions",
                "",
            ]
        )
        for col, img_base64 in eda_data["histogram_plots"].items():
            lines.append(f"### {col}")
            lines.append("")
            lines.append(f"![Histogramme de {col}]({img_base64})")
            lines.append("")

    # Boxplots
    if eda_data["boxplot_plots"]:
        lines.extend(
            [
                "## Boxplots",
                "",
            ]
        )
        for key, img_base64 in eda_data["boxplot_plots"].items():
            lines.append(f"### {key}")
            lines.append("")
            lines.append(f"![Boxplot {key}]({img_base64})")
            lines.append("")

    return "\n".join(lines)


def generate_project_report(
    project_dir: str,
    analysis_ids: list[str],
    output_format: str = "html",
) -> str:
    """Génère un rapport de projet multi-analyses à partir d'analyses sauvegardées.

    Args:
        project_dir: Répertoire contenant les projets/analyses sauvegardés.
        analysis_ids: Identifiants des analyses à inclure.
        output_format: "html" ou "markdown".

    Returns:
        Rapport rendu (HTML ou Markdown).
    """
    from app.data.transform_log import TransformLog
    from app.reproducibility.project import load_project

    if not isinstance(project_dir, str) or not project_dir:
        raise InvalidMethodInputError("Le paramètre 'project_dir' doit être une chaîne non vide.")
    if not isinstance(analysis_ids, list) or not analysis_ids:
        raise InvalidMethodInputError("Le paramètre 'analysis_ids' doit contenir au moins un identifiant.")
    if output_format not in {"html", "markdown"}:
        raise InvalidMethodInputError("output_format doit être 'html' ou 'markdown'.")

    base = Path(project_dir)
    if not base.exists():
        raise InvalidMethodInputError(f"Le répertoire projet n'existe pas : {project_dir}")

    projects = []
    for aid in analysis_ids:
        if not isinstance(aid, str) or not aid:
            raise InvalidMethodInputError("Chaque analysis_id doit être une chaîne non vide.")
        path = base / f"{aid}.json"
        if not path.exists():
            # also allow passing full path stem/name
            alt = base / aid
            if alt.exists():
                path = alt
            else:
                raise InvalidMethodInputError(f"Analyse introuvable : {aid}")
        projects.append(load_project(str(path)))

    # transform log
    transform_log = None
    for name in ["transform_log.json", "transforms.json", "transformations.json"]:
        candidate = base / name
        if candidate.exists():
            try:
                transform_log = TransformLog.from_json(candidate.read_text(encoding="utf-8"))
            except (ValueError, OSError, KeyError):
                transform_log = None
            break

    context = {
        "project_dir": str(base),
        "analyses": projects,
        "transform_log": transform_log,
    }
    if output_format == "html":
        return _render_project_report_html(context)
    return _render_project_report_markdown(context)


def _render_project_report_markdown(context: dict) -> str:
    projects = context["analyses"]
    transform_log = context["transform_log"]
    lines: list[str] = [
        "# Rapport de projet StatForge",
        "",
        f"**Répertoire :** {context['project_dir']}",
        f"**Nombre d'analyses :** {len(projects)}",
        "",
        "## Sommaire",
        "",
    ]
    for i, p in enumerate(projects, start=1):
        lines.append(f"{i}. `{p.project_id}` — {p.method} — {p.research_question}")
    lines.append("")

    for i, p in enumerate(projects, start=1):
        lines.extend([
            f"## Analyse {i} — {p.method}",
            "",
            f"- **ID :** {p.project_id}",
            f"- **Question :** {p.research_question}",
            f"- **Dataset :** {p.dataset_name}",
            f"- **N :** {p.sample_size}",
            f"- **Créée le :** {p.created_at}",
            "",
            "### Résultats",
            "",
        ])
        for k, v in p.estimates.items():
            pval = p.p_values.get(k)
            ptxt = f", p={pval}" if pval is not None else ""
            lines.append(f"- **{k}** : {v}{ptxt}")
        if not p.estimates:
            lines.append("- (aucune estimation)")
        lines.extend(["", "### Diagnostics", ""])
        if p.diagnostics:
            for d in p.diagnostics:
                lines.append(f"- [{d.get('severity', '')}] {d.get('code', '')}: {d.get('message', '')}")
        else:
            lines.append("- Aucun")
        lines.extend(["", "### Avertissements", ""])
        if p.warnings:
            for w in p.warnings:
                lines.append(f"- {w}")
        else:
            lines.append("- Aucun")
        lines.extend(["", "### Versions logicielles", ""])
        for k, v in (p.software_versions or {}).items():
            lines.append(f"- **{k}** : {v}")
        lines.append("")

    lines.extend(["## Journal des transformations", ""])
    if transform_log is None:
        lines.append("- Aucun journal de transformations trouvé.")
    else:
        for step in transform_log.steps:
            lines.append(f"- `{step.step_id}` — {step.operation} ({step.n_rows_before} -> {step.n_rows_after} lignes)")
        if not transform_log.steps:
            lines.append("- Journal présent mais vide.")
    lines.append("")
    return "\n".join(lines)


def _render_project_report_html(context: dict) -> str:
    projects = context["analyses"]
    transform_log = context["transform_log"]

    def esc(s: Any) -> str:
        return (
            str(s)
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
        )

    lines = [
        "<!doctype html><html><head><meta charset='utf-8'><title>Rapport de projet StatForge</title>",
        "<style>body{font-family:sans-serif;max-width:1000px;margin:2rem auto;padding:0 1rem;} table{border-collapse:collapse;width:100%;} th,td{border:1px solid #ccc;padding:6px;text-align:left;} .warn{color:#8a5a00;}</style>",
        "</head><body>",
        "<h1>Rapport de projet StatForge</h1>",
        f"<p><strong>Répertoire :</strong> {esc(context['project_dir'])}<br><strong>Nombre d'analyses :</strong> {len(projects)}</p>",
        "<h2>Sommaire</h2><ul>",
    ]
    for p in projects:
        lines.append(f"<li><code>{esc(p.project_id)}</code> — {esc(p.method)} — {esc(p.research_question)}</li>")
    lines.append("</ul>")

    for i, p in enumerate(projects, start=1):
        lines.extend([
            f"<h2>Analyse {i} — {esc(p.method)}</h2>",
            f"<p><strong>ID :</strong> {esc(p.project_id)}<br>",
            f"<strong>Question :</strong> {esc(p.research_question)}<br>",
            f"<strong>Dataset :</strong> {esc(p.dataset_name)}<br>",
            f"<strong>N :</strong> {p.sample_size}<br>",
            f"<strong>Créée le :</strong> {esc(p.created_at)}</p>",
            "<h3>Résultats</h3><table><thead><tr><th>Terme</th><th>Estimation</th><th>p-value</th></tr></thead><tbody>",
        ])
        for k, v in p.estimates.items():
            pval = p.p_values.get(k, "")
            lines.append(f"<tr><td>{esc(k)}</td><td>{esc(v)}</td><td>{esc(pval)}</td></tr>")
        if not p.estimates:
            lines.append("<tr><td colspan='3'>(aucune estimation)</td></tr>")
        lines.append("</tbody></table>")
        lines.append("<h3>Diagnostics</h3><ul>")
        if p.diagnostics:
            for d in p.diagnostics:
                lines.append(f"<li>[{esc(d.get('severity',''))}] {esc(d.get('code',''))}: {esc(d.get('message',''))}</li>")
        else:
            lines.append("<li>Aucun</li>")
        lines.append("</ul>")
        lines.append("<h3>Avertissements</h3><ul>")
        if p.warnings:
            for w in p.warnings:
                lines.append(f"<li class='warn'>{esc(w)}</li>")
        else:
            lines.append("<li>Aucun</li>")
        lines.append("</ul>")
        lines.append("<h3>Versions logicielles</h3><ul>")
        for k, v in (p.software_versions or {}).items():
            lines.append(f"<li><strong>{esc(k)}</strong> : {esc(v)}</li>")
        lines.append("</ul>")

    lines.append("<h2>Journal des transformations</h2><ul>")
    if transform_log is None:
        lines.append("<li>Aucun journal de transformations trouvé.</li>")
    else:
        for step in transform_log.steps:
            lines.append(f"<li><code>{esc(step.step_id)}</code> — {esc(step.operation)} ({step.n_rows_before} -> {step.n_rows_after} lignes)</li>")
        if not transform_log.steps:
            lines.append("<li>Journal présent mais vide.</li>")
    lines.append("</ul></body></html>")
    return "\n".join(lines)
