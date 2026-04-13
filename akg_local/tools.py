"""
akg_local.tools
~~~~~~~~~~~~~~~

LangChain-compatible tools that agents can invoke at runtime to
interact with the knowledge graph.

These are decorated with ``@tool`` from ``langchain_core`` so they
integrate seamlessly into any LangChain / LangGraph agent executor.
"""

from __future__ import annotations

import logging
from typing import List, Optional

from langchain_core.tools import tool

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level references — set by AKGLibrary.create_tools()
# ---------------------------------------------------------------------------
_library_graph = None
_akg_state = None


def bind_tools(library_graph, state) -> None:
    """
    Bind the tool functions to a live ``AKGLibraryGraph`` and
    ``AKGState``.  Must be called before agents invoke the tools.
    """
    global _library_graph, _akg_state
    _library_graph = library_graph
    _akg_state = state


# ---------------------------------------------------------------------------
# Agent Tools
# ---------------------------------------------------------------------------

@tool
def query_library(node_id: str) -> str:
    """
    Query the AKG knowledge graph for nodes connected to `node_id`.

    Use this when you need additional context beyond what was
    automatically injected into your prompt.  Returns the raw text
    of all directly connected nodes.

    Args:
        node_id: The ID of the node to query.

    Returns:
        Formatted text of connected nodes, or an error message.
    """
    if _library_graph is None:
        return "Error: AKG tools not initialised. Call bind_tools() first."
    try:
        return _library_graph.get_connected_text(node_id)
    except Exception as e:
        logger.error("query_library failed for '%s': %s", node_id, e)
        return f"Error querying node '{node_id}': {e}"


@tool
def list_dependencies(node_id: str) -> str:
    """
    List all nodes that `node_id` depends on (outgoing DEPENDS_ON edges).

    Use this to understand the dependency graph before making changes.

    Args:
        node_id: The node to inspect.

    Returns:
        Comma-separated list of dependency node IDs, or a message if none.
    """
    if _library_graph is None:
        return "Error: AKG tools not initialised. Call bind_tools() first."
    try:
        deps = _library_graph.get_dependencies(node_id)
        if deps:
            return f"Dependencies of '{node_id}': {', '.join(deps)}"
        return f"Node '{node_id}' has no outgoing dependencies."
    except Exception as e:
        logger.error("list_dependencies failed for '%s': %s", node_id, e)
        return f"Error: {e}"


@tool
def list_dependents(node_id: str) -> str:
    """
    List all nodes that depend on `node_id` (incoming DEPENDS_ON edges).

    Use this to understand downstream impact before modifying a node.

    Args:
        node_id: The node to inspect.

    Returns:
        Comma-separated list of dependent node IDs, or a message if none.
    """
    if _library_graph is None:
        return "Error: AKG tools not initialised. Call bind_tools() first."
    try:
        deps = _library_graph.get_dependents(node_id)
        if deps:
            return f"Dependents of '{node_id}': {', '.join(deps)}"
        return f"No nodes depend on '{node_id}'."
    except Exception as e:
        logger.error("list_dependents failed for '%s': %s", node_id, e)
        return f"Error: {e}"


@tool
def update_node(node_id: str, new_text: str) -> str:
    """
    Update the text of an existing node and trigger blast-radius
    invalidation so that all agents re-read impacted downstream nodes.

    ⚠️ This will cause agents to 'forget' downstream nodes — they will
    be re-injected on the next routing pass.

    Args:
        node_id: The node to update.
        new_text: The new raw text content.

    Returns:
        Confirmation message with blast radius details.
    """
    if _library_graph is None or _akg_state is None:
        return "Error: AKG tools not initialised. Call bind_tools() first."

    from .invalidator import invalidate_and_update_vault

    try:
        invalidate_and_update_vault(
            modified_node_id=node_id,
            new_text=new_text,
            state=_akg_state,
            library_graph=_library_graph,
        )
        impacted = _library_graph.traverse_blast_radius(node_id)
        return (
            f"✓ Node '{node_id}' updated. "
            f"Blast radius: {len(impacted)} downstream node(s) invalidated."
        )
    except Exception as e:
        logger.error("update_node failed for '%s': %s", node_id, e)
        return f"Error updating node '{node_id}': {e}"


def get_all_tools() -> list:
    """Return a list of all AKG tools for binding to an agent."""
    return [query_library, list_dependencies, list_dependents, update_node]
