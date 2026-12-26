"""Services de rapports, visualisations et exécution sandboxée (T32.4).

L'UI ne génère ni ne persiste directement les rapports ou graphiques : elle
passe par ces cas d'usage, qui écrivent sous le dossier projet confiné.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.core.context import RuntimeContext
from app.core.storage import StoragePaths
from app.reports.generator import generate_report as _generate_report
from app.reports.visualizer import (
    generate_coefficient_plot as _generate_coefficient_plot,
)
from app.results.models import AnalysisResult
from app.security.sandbox import run_sandboxed
from app.services.data import get_dataset

SANDBOX_TIMEOUT_SECONDS = 15
SANDBOX_MAX_MEMORY_MB = 512


def _generate_print_suffix(method: str) -> str:
    """Génère un bloc print() adapté à la méthode statistique."""
    suffixes = {
        "chi_square": (
            "print('=== Résultats du test du chi-carré ===')\n"
            "print(f'Statistique chi2 : {chi2:.4f}')\n"
            "print(f'p-value : {p:.4e}')\n"
            "print(f'Degrés de liberté : {dof}')\n"
            "print('\\nTable de contingence :')\n"
            "print(contingency)\n"
        ),
        "t_test": (
            "print('=== Résultats du test t ===')\n"
            "print(f'Statistique t : {t_stat:.4f}')\n"
            "print(f'p-value : {p_value:.4e}')\n"
            "print(f'Degrés de liberté : {dof}')\n"
        ),
        "anova": (
            "print('=== Résultats de l\\'ANOVA ===')\n"
            "print(f'Statistique F : {f_stat:.4f}')\n"
            "print(f'p-value : {p_value:.4e}')\n"
            "print(f'Degrés de liberté (inter) : {df_between}')\n"
            "print(f'Degrés de liberté (intra) : {df_within}')\n"
        ),
        "linear_regression": (
            "print('=== Résultats de la régression linéaire ===')\n"
            "print(model.summary())\n"
        ),
        "logistic_regression": (
            "print('=== Résultats de la régression logistique ===')\n"
            "print(model.summary())\n"
        ),
        "multinomial_logistic_regression": (
            "print('=== Résultats de la régression logistique multinomiale ===')\n"
            "print(model.summary())\n"
        ),
    }
    return suffixes.get(method, "")


def generate_report(
    ctx: RuntimeContext,
    result: AnalysisResult,
    output_format: str = "html",
) -> str:
    """Génère le rapport HTML ou Markdown d'un résultat d'analyse."""
    return _generate_report(result=result, output_format=output_format)


def generate_coefficient_plot(
    ctx: RuntimeContext,
    project_id: str,
    result: AnalysisResult,
) -> bytes | None:
    """Génère le graphique du résultat sous ``reports/plots`` du projet.

    Retourne les octets PNG pour affichage et téléchargement par l'UI.
    """
    filename = f"coef_plot_{result.method}.png"
    paths = StoragePaths(ctx)
    with (
        paths.open_project(project_id) as project_dir,
        project_dir.open_dir("reports", create=True) as reports_dir,
        reports_dir.open_dir("plots", create=True) as plots_dir,
    ):
        paths.verify_tree(project_id)
        output_dir = paths.project_dir(project_id) / "reports" / "plots"
        try:
            _generate_coefficient_plot(
                result=result,
                output_dir=str(output_dir),
                filename=filename,
            )
        except ValueError:
            return None
        with plots_dir.open_read(filename) as handle:
            plot_bytes = handle.read()
        return plot_bytes


def _build_sandbox_code(
    ctx: RuntimeContext,
    project_id: str,
    result: AnalysisResult,
    dataset_id: str | None,
) -> str:
    sandbox_code = result.generated_code
    if dataset_id is None:
        return sandbox_code

    metadata = get_dataset(ctx, project_id, dataset_id)
    stored_source = str(metadata.get("stored_source", ""))
    if not stored_source:
        return sandbox_code
    paths = StoragePaths(ctx)
    paths.verify_tree(project_id)
    source_path = (
        paths.project_dir(project_id) / "datasets" / dataset_id / stored_source
    )
    extension = Path(stored_source).suffix.lower()
    if extension == ".csv":
        load_code = (
            f'import pandas as pd\ndf = pd.read_csv(r"{source_path}")\n'
        )
    elif extension in (".xlsx", ".xls"):
        load_code = (
            f'import pandas as pd\ndf = pd.read_excel(r"{source_path}")\n'
        )
    elif extension == ".sav":
        load_code = (
            "import pandas as pd\nimport pyreadstat\n"
            f'df, _ = pyreadstat.read_sav(r"{source_path}")\n'
        )
    else:
        load_code = (
            f'import pandas as pd\ndf = pd.read_csv(r"{source_path}")\n'
        )
    sandbox_code = load_code + sandbox_code
    print_suffix = _generate_print_suffix(result.method)
    if print_suffix:
        sandbox_code += "\n" + print_suffix
    return sandbox_code


def run_analysis_sandbox(
    ctx: RuntimeContext,
    project_id: str,
    result: AnalysisResult,
    dataset_id: str | None = None,
) -> dict[str, Any]:
    """Exécute le code reproductible dans la sandbox de sécurité."""
    code = _build_sandbox_code(ctx, project_id, result, dataset_id)
    return run_sandboxed(
        code=code,
        timeout_seconds=SANDBOX_TIMEOUT_SECONDS,
        max_memory_mb=SANDBOX_MAX_MEMORY_MB,
    )
