"""
akg_local.library
~~~~~~~~~~~~~~~~~

Brain 1 — **The Library** (Neo4j Reality Graph).

This module owns all interactions with the Neo4j knowledge graph:
storing atomic nodes, managing ``DEPENDS_ON`` edges, and executing
multi-hop traversals for blast-radius computation.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any, Dict, List, Optional

from neo4j import GraphDatabase, Driver, Session

from .config import AKGConfig
from .schema import AtomicNode, EdgeRelation, NodeType

logger = logging.getLogger(__name__)


class AKGLibraryGraph:
    """
    Manages the Neo4j *Reality Graph* — the persistent store of atomic
    nodes and their structural relationships.

    Usage::

        graph = AKGLibraryGraph(config)
        graph.store_node(node)
        deps = graph.get_dependents("fn_main")
        graph.close()
    """

    def __init__(self, config: AKGConfig) -> None:
        self._config = config
        self._driver: Driver = GraphDatabase.driver(
            config.neo4j_uri,
            auth=config.neo4j_auth,
        )
        logger.info("Connected to Neo4j at %s", config.neo4j_uri)

    # ── Lifecycle ───────────────────────────────────────────────────

    def close(self) -> None:
        """Close the underlying Neo4j driver."""
        self._driver.close()
        logger.info("Neo4j driver closed.")

    def __enter__(self) -> "AKGLibraryGraph":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    @contextmanager
    def _session(self) -> Session:
        """Yield a Neo4j session, respecting the configured database."""
        session = self._driver.session(database=self._config.database)
        try:
            yield session
        finally:
            session.close()

    # ── Schema Bootstrap ────────────────────────────────────────────

    def ensure_indexes(self) -> None:
        """Create uniqueness constraint / index on ``AtomicNode.id``."""
        with self._session() as session:
            session.run(
                "CREATE CONSTRAINT IF NOT EXISTS "
                "FOR (n:AtomicNode) REQUIRE n.id IS UNIQUE"
            )
            logger.info("Neo4j indexes ensured.")

    # ── Node CRUD ───────────────────────────────────────────────────

    def store_node(self, node: AtomicNode) -> None:
        """
        Upsert an ``AtomicNode`` into Neo4j.

        If a node with the same ``id`` exists its text and metadata
        are updated in-place.
        """
        with self._session() as session:
            session.run(
                """
                MERGE (n:AtomicNode {id: $id})
                SET n.text        = $text,
                    n.node_type   = $node_type,
                    n.source_file = $source_file,
                    n.metadata    = $metadata
                """,
                id=node.id,
                text=node.text,
                node_type=node.node_type.value,
                source_file=node.source_file,
                metadata=str(node.metadata),
            )
        logger.debug("Stored node %s", node.id)

    def store_nodes(self, nodes: List[AtomicNode]) -> None:
        """Bulk-upsert a list of nodes."""
        for node in nodes:
            self.store_node(node)

    def get_node(self, node_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a single node by ID.  Returns ``None`` if missing."""
        with self._session() as session:
            result = session.run(
                "MATCH (n:AtomicNode {id: $id}) RETURN n",
                id=node_id,
            )
            record = result.single()
            if record:
                return dict(record["n"])
        return None

    def delete_node(self, node_id: str) -> None:
        """Delete a node and all its relationships."""
        with self._session() as session:
            session.run(
                "MATCH (n:AtomicNode {id: $id}) DETACH DELETE n",
                id=node_id,
            )
        logger.debug("Deleted node %s", node_id)

    # ── Dependency Edges ────────────────────────────────────────────

    def add_dependency(self, from_id: str, to_id: str) -> None:
        """
        Create ``(from_node)-[:DEPENDS_ON]->(to_node)``.

        Both nodes are auto-created as stubs if they don't exist.
        """
        with self._session() as session:
            session.run(
                """
                MERGE (a:AtomicNode {id: $from_id})
                MERGE (b:AtomicNode {id: $to_id})
                MERGE (a)-[:DEPENDS_ON]->(b)
                """,
                from_id=from_id,
                to_id=to_id,
            )
        logger.debug("Edge: %s -[:DEPENDS_ON]-> %s", from_id, to_id)

    def add_dependencies(self, node: AtomicNode) -> None:
        """Create ``DEPENDS_ON`` edges from *node* to each of its deps."""
        for dep_id in node.depends_on:
            self.add_dependency(node.id, dep_id)

    def get_dependencies(self, node_id: str) -> List[str]:
        """Return IDs of nodes that *node_id* depends on (outgoing)."""
        with self._session() as session:
            result = session.run(
                """
                MATCH (n:AtomicNode {id: $id})-[:DEPENDS_ON]->(dep)
                RETURN dep.id AS dep_id
                """,
                id=node_id,
            )
            return [r["dep_id"] for r in result]

    def get_dependents(self, node_id: str) -> List[str]:
        """Return IDs of nodes that depend on *node_id* (incoming)."""
        with self._session() as session:
            result = session.run(
                """
                MATCH (n:AtomicNode {id: $id})<-[:DEPENDS_ON]-(dep)
                RETURN dep.id AS dep_id
                """,
                id=node_id,
            )
            return [r["dep_id"] for r in result]

    # ── Multi-hop Traversal ─────────────────────────────────────────

    def traverse_blast_radius(
        self,
        node_id: str,
        depth: Optional[int] = None,
    ) -> List[str]:
        """
        Find all nodes within *depth* hops that **depend on** *node_id*.

        This is the core query backing the Blast Radius Invalidator.

        Parameters:
            node_id: The modified node.
            depth: Max hops.  Falls back to ``config.blast_radius_depth``.

        Returns:
            List of impacted node IDs (does **not** include *node_id*
            itself).
        """
        depth = depth or self._config.blast_radius_depth
        with self._session() as session:
            result = session.run(
                f"""
                MATCH (n:AtomicNode {{id: $node_id}})
                      <-[:DEPENDS_ON*1..{depth}]-(dependent)
                RETURN DISTINCT dependent.id AS dep_id
                """,
                node_id=node_id,
            )
            return [r["dep_id"] for r in result]

    # ── Connectivity Helpers ────────────────────────────────────────

    def get_connected_text(self, node_id: str) -> str:
        """
        Return the concatenated raw text of nodes directly connected
        to *node_id* (used by the ``query_library`` agent tool).
        """
        with self._session() as session:
            result = session.run(
                """
                MATCH (n:AtomicNode {id: $node_id})-->(connected)
                RETURN connected.id AS cid, connected.text AS text
                """,
                node_id=node_id,
            )
            blocks = [
                f"--- {r['cid']} ---\n{r['text']}"
                for r in result
                if r["text"]
            ]
            return "\n\n".join(blocks) if blocks else f"No connected nodes found for '{node_id}'."

    # ── Clearing ────────────────────────────────────────────────────

    def clear_all(self) -> None:
        """⚠️  Delete every node and relationship. Use with caution."""
        with self._session() as session:
            session.run("MATCH (n) DETACH DELETE n")
        logger.warning("All Neo4j data cleared.")
