"""
akg-local — Agentic Knowledge Graph for Local LLM Pipelines
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Solve *Context Bloat* in multi-agent LLM pipelines using an Atomic
Dual-Brain Paradigm with zero-loss reasoning.

Quick start::

    from akg_local import AKGLibrary

    akg = AKGLibrary(neo4j_uri="bolt://localhost:7687",
                     auth=("neo4j", "password"))

    # Ingest a Python file → atomic nodes
    akg.ingest_file("main.py")

    # Create pipeline state
    state = akg.create_state(agents=["pm", "dev", "qa"])

    # Route knowledge between agents (zero-loss diffing)
    result = akg.route(state, sender="pm", receiver="dev",
                       target_nodes=["fn_main", "fn_helper"])

    # Invalidate on change (blast radius)
    akg.invalidate("fn_main", state)

For more details see the project README.
"""

from __future__ import annotations

__version__ = "0.1.0"

# ── Public API re-exports ───────────────────────────────────────────

from .schema import (
    AKGState,
    AtomicNode,
    EdgeRelation,
    NodeType,
    create_initial_state,
)
from .config import AKGConfig
from .ledger import EpistemicLedger
from .library import AKGLibraryGraph
from .ingestion import (
    BaseIngester,
    PythonIngester,
    TextIngester,
    ingest_file,
    ingest_to_vault,
)
from .invalidator import (
    calculate_blast_radius_and_reset,
    invalidate_and_update_vault,
)
from .router import ledger_router_node, route_between_agents
from .tools import bind_tools, get_all_tools

# ── High-Level Facade ──────────────────────────────────────────────

import logging
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class AKGLibrary:
    """
    Unified facade that ties both brains, ingestion, routing, and
    invalidation into a single, ergonomic interface.

    Designed to be the **only** import most users need::

        from akg_local import AKGLibrary
        akg = AKGLibrary(neo4j_uri="bolt://localhost:7687",
                         auth=("neo4j", "password"))

    Parameters:
        neo4j_uri: Bolt connection string.
        auth: ``(user, password)`` tuple.
        blast_radius_depth: Max hops for invalidation traversal.
        database: Neo4j database name (optional).
        config: Pre-built ``AKGConfig`` — overrides the above args.
    """

    def __init__(
        self,
        neo4j_uri: str = "bolt://localhost:7687",
        auth: Tuple[str, str] = ("neo4j", "password"),
        blast_radius_depth: int = 3,
        database: Optional[str] = None,
        config: Optional[AKGConfig] = None,
    ) -> None:
        self._config = config or AKGConfig(
            neo4j_uri=neo4j_uri,
            neo4j_user=auth[0],
            neo4j_password=auth[1],
            blast_radius_depth=blast_radius_depth,
            database=database,
        )
        self._graph = AKGLibraryGraph(self._config)
        self._graph.ensure_indexes()
        logger.info("AKGLibrary initialised (URI: %s).", self._config.neo4j_uri)

    # ── Lifecycle ───────────────────────────────────────────────────

    def close(self) -> None:
        """Cleanly shut down the Neo4j driver."""
        self._graph.close()

    def __enter__(self) -> "AKGLibrary":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ── Properties ──────────────────────────────────────────────────

    @property
    def config(self) -> AKGConfig:
        return self._config

    @property
    def graph(self) -> AKGLibraryGraph:
        """Direct access to Brain 1 (Neo4j)."""
        return self._graph

    # ── State Management ────────────────────────────────────────────

    def create_state(
        self,
        agents: Optional[List[str]] = None,
        vault: Optional[Dict[str, str]] = None,
    ) -> AKGState:
        """Create a fresh ``AKGState`` with optional pre-registration."""
        return create_initial_state(vault=vault, agents=agents)

    # ── Ingestion ───────────────────────────────────────────────────

    def ingest_file(
        self,
        filepath: str,
        state: Optional[AKGState] = None,
    ) -> List[AtomicNode]:
        """
        Shatter a file into atomic nodes, store them in Neo4j, and
        optionally load them into a state's vault.

        Returns the list of created nodes.
        """
        nodes = ingest_file(filepath)

        # Store in Neo4j (Brain 1)
        self._graph.store_nodes(nodes)
        for node in nodes:
            self._graph.add_dependencies(node)

        # Optionally load vault (Brain 2 side)
        if state is not None:
            ingest_to_vault(nodes, state)

        logger.info(
            "Ingested '%s' → %d node(s) stored.", filepath, len(nodes),
        )
        return nodes

    def ingest_text(
        self,
        text: str,
        source_name: str = "inline",
        state: Optional[AKGState] = None,
    ) -> List[AtomicNode]:
        """Ingest raw text (paragraph-based splitting)."""
        ingester = TextIngester()
        nodes = ingester.ingest(text, source_file=source_name)
        self._graph.store_nodes(nodes)
        for node in nodes:
            self._graph.add_dependencies(node)
        if state is not None:
            ingest_to_vault(nodes, state)
        return nodes

    # ── Routing ─────────────────────────────────────────────────────

    def route(
        self,
        state: AKGState,
        sender: str,
        receiver: str,
        target_nodes: List[str],
        task_instructions: str = "",
    ) -> Dict[str, list]:
        """
        Run the epistemic router: inject only the knowledge *delta*
        into the receiver's prompt.
        """
        return route_between_agents(
            state, sender, receiver, target_nodes, task_instructions,
        )

    # ── Invalidation ────────────────────────────────────────────────

    def invalidate(
        self,
        modified_node_id: str,
        state: AKGState,
        new_text: Optional[str] = None,
    ) -> AKGState:
        """
        Trigger blast-radius invalidation for a modified node.

        If *new_text* is provided the vault and Neo4j are also updated.
        """
        if new_text is not None:
            return invalidate_and_update_vault(
                modified_node_id, new_text, state, self._graph,
            )
        return calculate_blast_radius_and_reset(
            modified_node_id, state, self._graph,
        )

    # ── Tools ───────────────────────────────────────────────────────

    def create_tools(self, state: AKGState) -> list:
        """
        Return a list of LangChain tools bound to this instance.

        The tools persist a reference to the graph and state so agents
        can invoke them autonomously.
        """
        bind_tools(self._graph, state)
        return get_all_tools()


# ── Module-level convenience ────────────────────────────────────────

__all__ = [
    # Facade
    "AKGLibrary",
    # Schema
    "AKGState",
    "AtomicNode",
    "NodeType",
    "EdgeRelation",
    "create_initial_state",
    # Config
    "AKGConfig",
    # Brain 1
    "AKGLibraryGraph",
    # Brain 2
    "EpistemicLedger",
    # Ingestion
    "BaseIngester",
    "PythonIngester",
    "TextIngester",
    "ingest_file",
    "ingest_to_vault",
    # Invalidation
    "calculate_blast_radius_and_reset",
    "invalidate_and_update_vault",
    # Router
    "ledger_router_node",
    "route_between_agents",
    # Tools
    "bind_tools",
    "get_all_tools",
    # Version
    "__version__",
]
