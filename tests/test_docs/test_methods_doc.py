"""T31.3 — docs/methods.md généré depuis le registre."""

from pathlib import Path

from app.statistics.registry import list_methods


def test_methods_doc_matches_registry() -> None:
    text = Path("docs/methods.md").read_text(encoding="utf-8")
    methods = list_methods()
    # every method id present
    for m in methods:
        assert f"| {m.method_id} |" in text
    # basic header
    assert "# Catalogue des méthodes (généré)" in text
