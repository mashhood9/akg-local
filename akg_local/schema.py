"""
akg_local.schema
~~~~~~~~~~~~~~~~

Core data structures for the Agentic Knowledge Graph.

Defines the canonical state schema (AKGState), the atomic node model,
and supporting enums used throughout the library.
"""

from __future__ import annotations

import operator
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Annotated, Any, Dict, List, Optional, TypedDict

import networkx as nx


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class NodeType(str, Enum):
    """Classification of atomic knowledge nodes."""

    FUNCTION = "function"
    CLASS = "class"
    METHOD = "method"
    PARAGRAPH = "paragraph"
    BLOCK = "block"
    IMPORT = "import"
    MODULE_DOCSTRING = "module_docstring"
    CUSTOM = "custom"


class EdgeRelation(str, Enum):
    """Canonical edge labels used across both brains."""

    DEPENDS_ON = "DEPENDS_ON"
    HAS_READ = "HAS_READ"
    CONTAINS = "CONTAINS"


# ---------------------------------------------------------------------------
# Atomic Node Model
# ---------------------------------------------------------------------------

@dataclass
class AtomicNode:
    """
    A single, discrete chunk of knowledge — the fundamental unit of
    the Agentic Knowledge Graph.

    Every document, file, or artifact is *shattered* into a list of
    ``AtomicNode`` instances before entering the graph.
    """

    id: str
    text: str
    node_type: NodeType
    source_file: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    # Optional: list of node IDs this node depends on
    depends_on: List[str] = field(default_factory=list)

    @staticmethod
    def generate_id(prefix: str = "node") -> str:
        """Generate a unique node ID with an optional prefix."""
        short_uuid = uuid.uuid4().hex[:8]
        return f"{prefix}_{short_uuid}"


# ---------------------------------------------------------------------------
# LangGraph State Schema
# ---------------------------------------------------------------------------

class AKGState(TypedDict, total=False):
    """
    Canonical state for the AKG pipeline.

    Designed to be used directly as a LangGraph ``StateGraph`` state.

    Attributes:
        context_vault: Stores ONLY atomic chunks of raw text, keyed
            by node ID.  This is the single source of truth for node
            content during a pipeline run.
        epistemic_ledger: A ``networkx.DiGraph`` that tracks which
            agents have read which nodes via ``HAS_READ`` edges.
            Contains **no text** — only node-ID ↔ agent-name edges.
        current_sender: The agent name originating the current message.
        current_receiver: The agent name that should receive the
            current message.
        active_routing_nodes: Node IDs that should be considered for
            injection by the epistemic router on the current turn.
        messages: Append-only message list (LangGraph reducer pattern).
        metadata: Arbitrary metadata for pipeline-level state.
    """

    context_vault: Dict[str, str]
    epistemic_ledger: nx.DiGraph
    current_sender: str
    current_receiver: str
    active_routing_nodes: List[str]
    messages: Annotated[List[dict], operator.add]
    metadata: Dict[str, Any]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def create_initial_state(
    vault: Optional[Dict[str, str]] = None,
    agents: Optional[List[str]] = None,
) -> AKGState:
    """
    Create a fresh ``AKGState`` with sensible defaults.

    Parameters:
        vault: Pre-populated context vault.  Defaults to empty.
        agents: Agent names to pre-register in the ledger.

    Returns:
        A fully-initialised ``AKGState`` dict.
    """
    ledger = nx.DiGraph()
    if agents:
        for agent in agents:
            ledger.add_node(agent, kind="agent")

    return AKGState(
        context_vault=vault or {},
        epistemic_ledger=ledger,
        current_sender="",
        current_receiver="",
        active_routing_nodes=[],
        messages=[],
        metadata={},
    )
