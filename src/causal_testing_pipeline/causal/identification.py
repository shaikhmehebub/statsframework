"""Causal estimand identification using DoWhy or NetworkX back-door criterion."""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import pandas as pd

try:
    from dowhy import CausalModel

    HAS_DOWHY = True
except ImportError:  # pragma: no cover
    CausalModel = None  # type: ignore[assignment,misc]
    HAS_DOWHY = False


@dataclass
class IdentifiedEstimandResult:
    """Container for an identified causal estimand and its adjustment set."""

    treatment: str
    outcome: str
    backdoor_variables: list[str]
    backend: str
    dowhy_model: object | None = None
    dowhy_estimand: object | None = None


def identify_backdoor_estimand(
    df: pd.DataFrame,
    graph: nx.DiGraph,
    treatment: str,
    outcome: str,
) -> IdentifiedEstimandResult:
    """Identify a valid back-door adjustment set for treatment -> outcome."""
    if treatment not in graph or outcome not in graph:
        raise ValueError(f"Both '{treatment}' and '{outcome}' must exist in the causal graph.")

    if HAS_DOWHY:
        model = CausalModel(
            data=df,
            treatment=treatment,
            outcome=outcome,
            graph=graph,
        )
        estimand = model.identify_effect(proceed_when_unidentifiable=True)
        backdoor_vars = list(estimand.get_backdoor_variables())
        return IdentifiedEstimandResult(
            treatment=treatment,
            outcome=outcome,
            backdoor_variables=backdoor_vars,
            backend="dowhy",
            dowhy_model=model,
            dowhy_estimand=estimand,
        )

    # Pure NetworkX back-door identification: parents of treatment that are non-descendants
    descendants_of_treatment = nx.descendants(graph, treatment)
    candidate_confounders = [
        node
        for node in graph.predecessors(treatment)
        if node != outcome and node not in descendants_of_treatment and node in df.columns
    ]
    return IdentifiedEstimandResult(
        treatment=treatment,
        outcome=outcome,
        backdoor_variables=sorted(candidate_confounders),
        backend="networkx_backdoor",
    )
