"""DAG causal et ensemble d'ajustement backdoor (Phase 24 T24.1).

Le DAG est fourni explicitement par l'utilisateur (jamais inféré). La fonction
vérifie l'absence de cycle et retourne un ensemble d'ajustement backdoor minimal
lorsqu'il en existe un.

Portée volontairement limitée (spec T24.1) : critère backdoor classique sur DAG.
Les cas complexes (front-door, graphes non identifiables, ID général) ne sont
pas traités et conduisent à une erreur explicite plutôt qu'à un résultat faux.
"""

from __future__ import annotations

from typing import Any

from app.errors import DependencyMissingError, InvalidMethodInputError


def _require_networkx() -> Any:
    try:
        import networkx as nx
    except ImportError as exc:
        raise DependencyMissingError(
            "networkx est requis pour l'analyse de DAG causal. "
            "Installez-le avec : uv add --optional causal networkx"
        ) from exc
    return nx


def _normalize_node(value: Any, role: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise InvalidMethodInputError(
            f"Le paramètre '{role}' doit être une chaîne non vide."
        )
    return value


def _normalize_edges(edges: list[tuple[str, str]]) -> list[tuple[str, str]]:
    if not isinstance(edges, list):
        raise InvalidMethodInputError(
            "Le paramètre 'edges' doit être une liste de couples (source, cible)."
        )
    normalized: list[tuple[str, str]] = []
    for i, edge in enumerate(edges):
        if (
            not isinstance(edge, (tuple, list))
            or len(edge) != 2
        ):
            raise InvalidMethodInputError(
                f"L'arête à l'index {i} doit être un couple (source, cible)."
            )
        source = _normalize_node(edge[0], f"edges[{i}].source")
        target = _normalize_node(edge[1], f"edges[{i}].target")
        if source == target:
            raise InvalidMethodInputError(
                f"L'arête à l'index {i} forme une boucle sur '{source}', ce qui est interdit dans un DAG."
            )
        normalized.append((source, target))
    return normalized


def find_backdoor_adjustment_set(
    edges: list[tuple[str, str]],
    treatment: str,
    outcome: str,
) -> list[str]:
    """Trouve un ensemble d'ajustement backdoor minimal pour (treatment, outcome).

    Le DAG est fourni par l'utilisateur sous forme de liste d'arêtes orientées.
    La fonction vérifie que le graphe est un DAG, puis applique le critère
    backdoor classique : un ensemble Z est valide s'il ne contient aucun
    descendant du traitement et s'il bloque tous les chemins backdoor entre
    traitement et résultat (d-séparation dans le graphe privé des arêtes
    sortantes du traitement).

    Args:
        edges: Liste d'arêtes orientées ``(source, cible)``.
        treatment: Variable de traitement/exposition.
        outcome: Variable de résultat.

    Returns:
        Liste triée des variables à ajuster (peut être vide si aucun ajustement
        n'est nécessaire).

    Raises:
        InvalidMethodInputError: graphe invalide, cyclique, nœuds inconnus,
            ou aucun ensemble d'ajustement backdoor trouvé.
        DependencyMissingError: ``networkx`` absent.
    """
    nx = _require_networkx()
    treatment_name = _normalize_node(treatment, "treatment")
    outcome_name = _normalize_node(outcome, "outcome")
    if treatment_name == outcome_name:
        raise InvalidMethodInputError(
            "Les paramètres 'treatment' et 'outcome' doivent être différents."
        )
    normalized_edges = _normalize_edges(edges)

    graph = nx.DiGraph()
    graph.add_edges_from(normalized_edges)

    if not nx.is_directed_acyclic_graph(graph):
        raise InvalidMethodInputError(
            "Le graphe causal contient un cycle : un DAG est requis pour le "
            "critère backdoor."
        )

    for node, role in ((treatment_name, "treatment"), (outcome_name, "outcome")):
        if node not in graph.nodes:
            raise InvalidMethodInputError(
                f"Le nœud {role} '{node}' est absent du graphe causal fourni."
            )

    descendants = nx.descendants(graph, treatment_name)
    if outcome_name in descendants:
        # Causal path exists; that's fine, backdoor criterion still applies.
        pass

    # Graph with outgoing edges from treatment removed: only backdoor paths remain.
    backdoor_graph = graph.copy()
    backdoor_graph.remove_edges_from(list(graph.out_edges(treatment_name)))

    restricted = (
        set(graph.nodes()) - {treatment_name, outcome_name} - set(descendants)
    )

    try:
        from networkx.algorithms.d_separation import find_minimal_d_separator
    except ImportError as exc:  # pragma: no cover - depends on networkx version
        raise DependencyMissingError(
            "La version de networkx installée ne fournit pas "
            "find_minimal_d_separator. Mettez à jour networkx."
        ) from exc

    try:
        adjustment_set = find_minimal_d_separator(
            backdoor_graph,
            {treatment_name},
            {outcome_name},
            restricted=restricted,
        )
    except nx.NetworkXError as exc:
        raise InvalidMethodInputError(
            f"Impossible de calculer un ensemble d'ajustement backdoor : {exc}"
        ) from exc

    if adjustment_set is None:
        raise InvalidMethodInputError(
            "Aucun ensemble d'ajustement backdoor valide n'a été trouvé pour "
            f"treatment={treatment_name!r} et outcome={outcome_name!r}. "
            "Vérifiez le DAG (confusion non bloquable sans violer le critère "
            "backdoor) ou fournissez un DAG différent."
        )

    invalid = set(adjustment_set) & descendants
    if invalid:
        raise InvalidMethodInputError(
            "L'ensemble d'ajustement calculé contient des descendants du "
            f"traitement ({sorted(invalid)}), ce qui invalide le critère backdoor."
        )

    return sorted(str(node) for node in adjustment_set)
