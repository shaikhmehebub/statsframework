"""Directed Acyclic Graph (DAG) construction and validation."""

from __future__ import annotations

from pathlib import Path

import networkx as nx


def build_causal_graph(edges: list[tuple[str, str]]) -> nx.DiGraph:
    """Build and validate a Directed Acyclic Graph from (source, target) edge pairs."""
    graph = nx.DiGraph()
    graph.add_edges_from(edges)
    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError("Causal graph must be a Directed Acyclic Graph (DAG); cycle detected.")
    return graph


def load_causal_graph(gml_path: str | Path) -> nx.DiGraph:
    """Load and validate a causal DAG from a GML file."""
    graph = nx.read_gml(str(gml_path))
    if not isinstance(graph, nx.DiGraph):
        graph = nx.DiGraph(graph)
    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError(f"Graph at {gml_path} contains a cycle and is not a valid DAG.")
    return graph
