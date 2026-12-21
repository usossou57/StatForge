"""Tests T24.1 — DAG causal et ensemble d'ajustement backdoor."""

from __future__ import annotations

import pytest

from app.causal.dag import find_backdoor_adjustment_set
from app.errors import InvalidMethodInputError


def test_simple_confounder() -> None:
    # Z -> X, Z -> Y, X -> Y
    edges = [("Z", "X"), ("Z", "Y"), ("X", "Y")]
    assert find_backdoor_adjustment_set(edges, "X", "Y") == ["Z"]


def test_no_adjustment_needed() -> None:
    edges = [("X", "Y")]
    assert find_backdoor_adjustment_set(edges, "X", "Y") == []


def test_empty_adjustment_with_collider() -> None:
    # X -> C <- Y, X -> Y : collider C must NOT be adjusted for
    edges = [("X", "C"), ("Y", "C"), ("X", "Y")]
    assert find_backdoor_adjustment_set(edges, "X", "Y") == []


def test_multiple_confounders() -> None:
    edges = [("A", "X"), ("A", "Y"), ("B", "X"), ("B", "Y"), ("X", "Y")]
    result = find_backdoor_adjustment_set(edges, "X", "Y")
    assert set(result) == {"A", "B"}


def test_mediator_not_adjusted() -> None:
    # X -> M -> Y, X <- Z -> Y, Z -> M? no, keep simple:
    # X -> M -> Y and X <- Z -> M would be bad; use classic: X -> M -> Y, Z->X, Z->Y
    edges = [("X", "M"), ("M", "Y"), ("Z", "X"), ("Z", "Y")]
    result = find_backdoor_adjustment_set(edges, "X", "Y")
    # M is descendant of X, must not be adjusted; Z must be adjusted
    assert result == ["Z"]


def test_descendant_of_treatment_excluded() -> None:
    # X -> D, Z -> X, Z -> D, Z -> Y, X -> Y
    # D is descendant of treatment; adjusting for D would be bad.
    edges = [("X", "D"), ("Z", "X"), ("Z", "D"), ("Z", "Y"), ("X", "Y")]
    result = find_backdoor_adjustment_set(edges, "X", "Y")
    assert "D" not in result
    assert "Z" in result


def test_cycle_rejected() -> None:
    edges = [("X", "Y"), ("Y", "X")]
    with pytest.raises(InvalidMethodInputError, match="cycle"):
        find_backdoor_adjustment_set(edges, "X", "Y")


def test_unknown_node_rejected() -> None:
    edges = [("A", "B")]
    with pytest.raises(InvalidMethodInputError, match="absent"):
        find_backdoor_adjustment_set(edges, "X", "B")


def test_same_treatment_outcome_rejected() -> None:
    with pytest.raises(InvalidMethodInputError, match="différents"):
        find_backdoor_adjustment_set([("X", "Y")], "X", "X")


def test_invalid_edges_rejected() -> None:
    with pytest.raises(InvalidMethodInputError, match="couple"):
        find_backdoor_adjustment_set([("X",)], "X", "Y")  # type: ignore[list-item]
    with pytest.raises(InvalidMethodInputError, match="boucle"):
        find_backdoor_adjustment_set([("X", "X")], "X", "Y")


def test_no_backdoor_path_but_direct_effect() -> None:
    # X -> Y only
    assert find_backdoor_adjustment_set([("X", "Y")], "X", "Y") == []


def test_returns_sorted_list() -> None:
    edges = [("B", "X"), ("B", "Y"), ("A", "X"), ("A", "Y"), ("X", "Y")]
    result = find_backdoor_adjustment_set(edges, "X", "Y")
    assert result == sorted(result)
