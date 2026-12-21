"""Tests T23.1 — call_r_script_with_data (transport CSV pour gros volumes)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import app.r_bridge.bridge as bridge_module
from app.errors import InvalidMethodInputError
from app.r_bridge.bridge import call_r_script_with_data

requires_r = pytest.mark.skipif(
    not Path("/usr/bin/Rscript").exists()
    and not Path("/usr/local/bin/Rscript").exists(),
    reason="R n'est pas installé sur cette machine",
)

_TEST_SCRIPT = r"""
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3) stop("Usage: script.R input.csv output.json params.json")
input_csv <- args[1]
output_json <- args[2]
params_json <- args[3]

suppressPackageStartupMessages(library(jsonlite))
df <- read.csv(input_csv, stringsAsFactors = FALSE, check.names = FALSE)
params <- fromJSON(paste(readLines(params_json, warn = FALSE), collapse = "\n"))

res <- list(
  n_rows = nrow(df),
  n_cols = ncol(df),
  columns = names(df),
  mean_x = mean(df$x),
  n_missing_y = sum(is.na(df$y)),
  label = params$label,
  scale = params$scale
)
write(toJSON(res, auto_unbox = TRUE, digits = NA), output_json)
"""


@pytest.fixture
def test_script_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir()
    (scripts_dir / "echo_data.R").write_text(_TEST_SCRIPT, encoding="utf-8")
    monkeypatch.setattr(bridge_module, "_SCRIPTS_DIR", scripts_dir)
    return scripts_dir


@requires_r
def test_call_r_script_with_data_roundtrips_csv_and_params(
    test_script_dir: Path,
) -> None:
    df = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0],
            "y": [10.0, float("nan"), 30.0, 40.0],
            "groupe": ["a", "b", "a", "b"],
        }
    )
    result = call_r_script_with_data(
        "echo_data.R",
        df,
        {"label": "enquête", "scale": 2.5},
    )
    assert result["n_rows"] == 4
    assert result["n_cols"] == 3
    assert result["columns"] == ["x", "y", "groupe"]
    assert result["mean_x"] == pytest.approx(2.5)
    assert result["n_missing_y"] == 1
    assert result["label"] == "enquête"
    assert result["scale"] == pytest.approx(2.5)


@requires_r
def test_call_r_script_with_data_handles_large_dataframe(
    test_script_dir: Path,
) -> None:
    n = 20_000
    df = pd.DataFrame({"x": range(n), "y": [float(i) for i in range(n)]})
    result = call_r_script_with_data("echo_data.R", df, {"label": "gros", "scale": 1})
    assert result["n_rows"] == n
    assert result["mean_x"] == pytest.approx((n - 1) / 2)


@requires_r
def test_call_r_script_with_data_cleans_temporary_files(
    test_script_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work_dir = tmp_path / "travail"
    work_dir.mkdir()
    monkeypatch.setattr(bridge_module.tempfile, "tempdir", str(work_dir))
    df = pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]})
    call_r_script_with_data("echo_data.R", df, {"label": "tmp", "scale": 1})
    # Aucun répertoire ni fichier temporaire ne doit subsister.
    assert list(work_dir.iterdir()) == []


def test_call_r_script_with_data_missing_script() -> None:
    with pytest.raises(FileNotFoundError, match="introuvable"):
        call_r_script_with_data("inexistant.R", pd.DataFrame({"x": [1]}), {})


def test_call_r_script_with_data_rejects_bad_arguments() -> None:
    with pytest.raises(InvalidMethodInputError, match="DataFrame"):
        call_r_script_with_data("x.R", [1, 2], {})  # type: ignore[arg-type]
    with pytest.raises(InvalidMethodInputError, match="dictionnaire"):
        call_r_script_with_data("x.R", pd.DataFrame({"x": [1]}), [1])  # type: ignore[arg-type]


@requires_r
def test_call_r_script_with_data_raises_on_r_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir()
    (scripts_dir / "boom.R").write_text(
        'stop("échec volontaire")\n', encoding="utf-8"
    )
    monkeypatch.setattr(bridge_module, "_SCRIPTS_DIR", scripts_dir)
    with pytest.raises(RuntimeError, match="échoué"):
        call_r_script_with_data("boom.R", pd.DataFrame({"x": [1.0]}), {})
