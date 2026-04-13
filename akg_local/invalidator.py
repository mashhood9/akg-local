"""
akg_local.invalidator
~~~~~~~~~~~~~~~~~~~~~

Blast Radius Invalidation — the mechanism that prevents **logic
fragmentation** when upstream atomic nodes are modified.

Workflow:
    1. A node is modified.
    2. Neo4j traverses ``DEPENDS_ON`` edges up to *N* hops to find all
       impacted downstream nodes.
    3. The epistemic ledger aggressively severs every ``HAS_READ`` edge
       pointing to those downstream nodes — agents *forget* them.
    4. On the next routing pass the epistemic router automatically
       re-injects the (now-stale) nodes, forcing agents to re-read
       the updated content.
"""

from __future__ import annotations

import logging
from typing import List, Optional

from .config import AKGConfig
from .ledger import EpistemicLedger
from .library import AKGLibraryGraph
from .schema import AKGState

logger = logging.getLogger(__name__)


def calculate_blast_radius_and_reset(
    modified_node_id: str,
    state: AKGState,
    library_graph: AKGLibraryGraph,
    depth: Optional[int] = None,
) -> AKGState:
    """
    Core invalidation entry-point.

    When an atomic node changes, this function:

    1. Uses the Neo4j library graph to discover all downstream nodes
       that transitively depend on *modified_node_id*.
    2. Wraps the in-state ``epistemic_ledger`` in an ``EpistemicLedger``
       and severs all ``HAS_READ`` edges for the impacted nodes.
    3. Returns the updated state so the epistemic router will
       automatically re-inject the now-forgotten nodes.

    Parameters:
        modified_node_id: The ID of the node that was changed.
        state: Current ``AKGState``.
        library_graph: An initialised ``AKGLibraryGraph`` (Neo4j).
        depth: Override for max hop depth (falls back to config).

    Returns:
        The mutated ``AKGState`` with ledger edges severed.
    """
    # 1 — Discover impacted nodes via Neo4j multi-hop traversal
    impacted_nodes: List[str] = library_graph.traverse_blast_radius(
        modified_node_id,
        depth=depth,
    )

    if not impacted_nodes:
        logger.info(
            "Node '%s' has no downstream dependents — nothing to invalidate.",
            modified_node_id,
        )
        return state

    logger.warning(
        "Blast radius for '%s': %d impacted node(s) → %s",
        modified_node_id,
        len(impacted_nodes),
        impacted_nodes,
    )

    # 2 — Epistemic reset: sever HAS_READ edges for all agents
    ledger = EpistemicLedger(state["epistemic_ledger"])
    total_removed = ledger.reset_all_knowledge(impacted_nodes)

    logger.info(
        "Severed %d HAS_READ edge(s) across all agents.", total_removed,
    )

    # 3 — Optionally: also invalidate the modified node itself
    ledger.reset_node_completely(modified_node_id)

    return state


def invalidate_and_update_vault(
    modified_node_id: str,
    new_text: str,
    state: AKGState,
    library_graph: AKGLibraryGraph,
    depth: Optional[int] = None,
) -> AKGState:
    """
    Convenience wrapper: update a node's text in the vault **and**
    trigger blast-radius invalidation in one call.

    Parameters:
        modified_node_id: The node being updated.
        new_text: The new raw text for the node.
        state: Current ``AKGState``.
        library_graph: ``AKGLibraryGraph`` instance.
        depth: Override max hop depth.

    Returns:
        Updated ``AKGState``.
    """
    # Update vault
    state["context_vault"][modified_node_id] = new_text

    # Update Neo4j node text
    from .schema import AtomicNode, NodeType

    existing = library_graph.get_node(modified_node_id)
    if existing:
        library_graph.store_node(AtomicNode(
            id=modified_node_id,
            text=new_text,
            node_type=NodeType(existing.get("node_type", "custom")),
            source_file=existing.get("source_file", ""),
        ))

    # Blast radius
    return calculate_blast_radius_and_reset(
        modified_node_id, state, library_graph, depth,
    )
