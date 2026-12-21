"""Pont Python-R pour l'exécution de scripts R.

Ce module permet d'appeler des scripts R depuis Python en passant des données
via JSON, et de récupérer les résultats. Utilisé pour les méthodes statistiques
non disponibles en Python (ex: régression de Firth).
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

from app.errors import InvalidMethodInputError

# Chemin vers les scripts R
_SCRIPTS_DIR = Path(__file__).parent / "scripts"


def call_r_script(script_name: str, payload: dict, timeout: int = 60) -> dict:
    """Exécute un script R avec les données fournies en JSON.

    Écrit le payload dans un fichier JSON temporaire, appelle le script R
    via subprocess, et retourne le résultat lu depuis le fichier de sortie JSON.

    Args:
        script_name: Nom du script R (ex: 'firth_logistic.R').
        payload: Dictionnaire de données à passer au script R.
        timeout: Temps maximum d'exécution en secondes (défaut 60).

    Returns:
        Dictionnaire contenant les résultats du script R.

    Raises:
        FileNotFoundError: Si le script R n'existe pas.
        RuntimeError: Si R n'est pas installé ou si le script échoue.
        subprocess.TimeoutExpired: Si le script dépasse le timeout.
    """
    script_path = _SCRIPTS_DIR / script_name
    if not script_path.exists():
        raise FileNotFoundError(f"Script R introuvable : {script_path}")

    # Vérifie que R est installé
    try:
        subprocess.run(
            ["Rscript", "--version"],
            capture_output=True,
            check=True,
            timeout=5,
        )
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        raise RuntimeError(
            "R n'est pas installé ou n'est pas dans le PATH. "
            "Installe R avec : sudo apt install -y r-base r-base-dev"
        ) from e

    # Crée des fichiers temporaires pour l'entrée et la sortie
    with tempfile.TemporaryDirectory() as tmpdir:
        input_file = Path(tmpdir) / "input.json"
        output_file = Path(tmpdir) / "output.json"

        # Écrit le payload en JSON
        with open(input_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        # Appelle le script R
        try:
            result = subprocess.run(
                ["Rscript", str(script_path), str(input_file), str(output_file)],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=True,
            )
        except subprocess.CalledProcessError as e:
            raise RuntimeError(
                f"Le script R a échoué avec le code {e.returncode}.\n"
                f"stdout: {e.stdout}\n"
                f"stderr: {e.stderr}"
            ) from e
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(
                f"Le script R a dépassé le timeout de {timeout} secondes."
            ) from e

        # Lit le résultat JSON
        if not output_file.exists():
            raise RuntimeError(
                f"Le script R n'a pas produit de fichier de sortie : {output_file}"
            )

        with open(output_file, "r", encoding="utf-8") as f:
            return json.load(f)


def _ensure_r_available() -> None:
    """Vérifie que Rscript est disponible dans le PATH."""
    try:
        subprocess.run(
            ["Rscript", "--version"],
            capture_output=True,
            check=True,
            timeout=5,
        )
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        raise RuntimeError(
            "R n'est pas installé ou n'est pas dans le PATH. "
            "Installe R avec : sudo apt install -y r-base r-base-dev"
        ) from e


def call_r_script_with_data(
    script_name: str,
    df: pd.DataFrame,
    params: dict,
    timeout: int = 300,
) -> dict:
    """Exécute un script R sur un DataFrame volumineux via un fichier CSV.

    Le DataFrame n'est jamais sérialisé en JSON : il est écrit dans un CSV
    temporaire. Les paramètres (petits) sont écrits dans un JSON temporaire.
    Le script R reçoit trois arguments positionnels :
    ``Rscript <script> <input.csv> <output.json> <params.json>`` et doit
    écrire son résultat JSON dans ``<output.json>``. Les fichiers temporaires
    sont supprimés à la fin, y compris en cas d'erreur.

    Args:
        script_name: Nom du script R (ex: 'survey_mean.R').
        df: DataFrame à transmettre au script R.
        params: Dictionnaire de paramètres (petit volume, sérialisable JSON).
        timeout: Temps maximum d'exécution en secondes (défaut 300).

    Returns:
        Dictionnaire contenant les résultats du script R.

    Raises:
        FileNotFoundError: Si le script R n'existe pas.
        InvalidMethodInputError: Si ``df`` n'est pas un DataFrame ou si
            ``params`` n'est pas un dictionnaire.
        RuntimeError: Si R n'est pas installé, si le script échoue, dépasse
            le timeout ou ne produit pas de fichier de sortie.
    """
    if not isinstance(df, pd.DataFrame):
        raise InvalidMethodInputError(
            "Le paramètre 'df' doit être un pandas DataFrame."
        )
    if not isinstance(params, dict):
        raise InvalidMethodInputError(
            "Le paramètre 'params' doit être un dictionnaire."
        )

    script_path = _SCRIPTS_DIR / script_name
    if not script_path.exists():
        raise FileNotFoundError(f"Script R introuvable : {script_path}")

    _ensure_r_available()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        input_file = tmp_path / "input.csv"
        params_file = tmp_path / "params.json"
        output_file = tmp_path / "output.json"

        df.to_csv(input_file, index=False, encoding="utf-8")
        with open(params_file, "w", encoding="utf-8") as f:
            json.dump(params, f, ensure_ascii=False, indent=2)

        try:
            subprocess.run(
                [
                    "Rscript",
                    str(script_path),
                    str(input_file),
                    str(output_file),
                    str(params_file),
                ],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=True,
            )
        except subprocess.CalledProcessError as e:
            raise RuntimeError(
                f"Le script R a échoué avec le code {e.returncode}.\n"
                f"stdout: {e.stdout}\n"
                f"stderr: {e.stderr}"
            ) from e
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(
                f"Le script R a dépassé le timeout de {timeout} secondes."
            ) from e

        if not output_file.exists():
            raise RuntimeError(
                f"Le script R n'a pas produit de fichier de sortie : {output_file}"
            )

        with open(output_file, "r", encoding="utf-8") as f:
            return json.load(f)
