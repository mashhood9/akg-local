"""
akg_local.ledger
~~~~~~~~~~~~~~~~

Brain 2 — **The Epistemic Ledger** (NetworkX Router).

A lightweight, in-memory directed graph that contains **no text** —
only agent-name → node-ID edges labelled ``HAS_READ``.  It answers the
question *"Who knows what?"* and enables zero-loss context diffing.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Set

import networkx as nx

from .schema import EdgeRelation

logger = logging.getLogger(__name__)


class EpistemicLedger:
    """
    In-memory knowledge-tracking ledger built on ``networkx.DiGraph``.

    Edge semantics::

        (agent_name) -[HAS_READ]-> (node_id)

    The ledger deliberately stores **no payload text**.  It only knows
    node IDs and agent names, keeping memory usage negligible.
    """

    def __init__(self, graph: Optional[nx.DiGraph] = None) -> None:
        self._graph: nx.DiGraph = graph or nx.DiGraph()

    # ── Properties ──────────────────────────────────────────────────

    @property
    def graph(self) -> nx.DiGraph:
        """Return the underlying ``DiGraph`` (useful for state packing)."""
        return self._graph

    @property
    def agents(self) -> List[str]:
        """Return all registered agent names."""
        return [
            n for n, d in self._graph.nodes(data=True)
            if d.get("kind") == "agent"
        ]

    # ── Agent Registration ──────────────────────────────────────────

    def register_agent(self, agent: str) -> None:
        """Ensure *agent* exists as a node in the ledger."""
        if agent not in self._graph:
            self._graph.add_node(agent, kind="agent")
            logger.debug("Registered agent '%s' in ledger.", agent)

    # ── Read Tracking ───────────────────────────────────────────────

    def mark_as_read(self, agent: str, node_id: str) -> None:
        """Record that *agent* has read *node_id*."""
        self.register_agent(agent)
        if not self._graph.has_node(node_id):
            self._graph.add_node(node_id, kind="node")
        self._graph.add_edge(
            agent, node_id,
            relation=EdgeRelation.HAS_READ.value,
        )
        logger.debug("Ledger: %s -> HAS_READ -> %s", agent, node_id)

    def mark_many_as_read(self, agent: str, node_ids: List[str]) -> None:
        """Batch ``mark_as_read``."""
        for nid in node_ids:
            self.mark_as_read(agent, nid)

    def has_read(self, agent: str, node_id: str) -> bool:
        """Check whether *agent* has already read *node_id*."""
        return self._graph.has_edge(agent, node_id)

    # ── Knowledge Queries ───────────────────────────────────────────

    def get_known_nodes(self, agent: str) -> List[str]:
        """
        Return all node IDs that *agent* has read.

        Returns an empty list if the agent is not in the ledger.
        """
        if agent not in self._graph:
            return []
        return [
            target
            for target in self._graph.successors(agent)
            if self._graph.nodes[target].get("kind") == "node"
        ]

    def get_unknown_nodes(
        self,
        agent: str,
        target_nodes: List[str],
    ) -> List[str]:
        """
        Return the subset of *target_nodes* that *agent* has **not**
        read yet — i.e. the *delta* that needs injection.
        """
        known: Set[str] = set(self.get_known_nodes(agent))
        return [nid for nid in target_nodes if nid not in known]

    # ── Knowledge Reset (Blast Radius) ──────────────────────────────

    def reset_knowledge(self, agent: str, node_ids: List[str]) -> int:
        """
        Sever ``HAS_READ`` edges between *agent* and each node in
        *node_ids*.

        Returns the number of edges actually removed.
        """
        removed = 0
        for nid in node_ids:
            if self._graph.has_edge(agent, nid):
                self._graph.remove_edge(agent, nid)
                removed += 1
        if removed:
            logger.info(
                "Reset %d knowledge edges for agent '%s'.", removed, agent,
            )
        return removed

    def reset_all_knowledge(self, node_ids: List[str]) -> int:
        """
        Sever ``HAS_READ`` edges from **every** agent for each node
        in *node_ids*.  This is what Blast Radius Invalidation calls.

        Returns total edges removed.
        """
        total_removed = 0
        for agent in self.agents:
            total_removed += self.reset_knowledge(agent, node_ids)
        return total_removed

    def reset_node_completely(self, node_id: str) -> int:
        """
        Remove all incoming ``HAS_READ`` edges **to** *node_id*,
        regardless of agent.  Returns edges removed.
        """
        if node_id not in self._graph:
            return 0
        edges = list(self._graph.in_edges(node_id))
        self._graph.remove_edges_from(edges)
        logger.info(
            "Completely reset node '%s' — removed %d edges.", node_id, len(edges),
        )
        return len(edges)

    # ── Utilities ───────────────────────────────────────────────────

    def summary(self) -> dict:
        """Return a quick diagnostic summary of the ledger."""
        return {
            "agents": self.agents,
            "total_nodes": sum(
                1 for _, d in self._graph.nodes(data=True)
                if d.get("kind") == "node"
            ),
            "total_edges": self._graph.number_of_edges(),
        }
