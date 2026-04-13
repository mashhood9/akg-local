"""
akg_local.router
~~~~~~~~~~~~~~~~

The **Epistemic Router** — the zero-loss diffing engine that sits
between agents in a LangGraph pipeline.

When Agent A sends a message to Agent B, this router:

1. Checks the epistemic ledger to see which target nodes Agent B
   has **already** read.
2. Computes the *delta* — nodes B has not yet seen.
3. Injects **only** the delta text into the prompt.
4. Updates the ledger so future turns won't re-inject the same data.

This keeps every agent's context window flat and minimal.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

from .ledger import EpistemicLedger
from .schema import AKGState
from .utils import format_delta_prompt, format_node_block

logger = logging.getLogger(__name__)


def ledger_router_node(
    state: AKGState,
    task_instructions: str = "",
) -> Dict[str, list]:
    """
    LangGraph-compatible node function.

    Reads ``current_receiver`` and ``active_routing_nodes`` from state,
    diffs against the epistemic ledger, injects only unknown nodes, and
    returns a ``messages`` update dict.

    Parameters:
        state: The live ``AKGState``.
        task_instructions: Optional suffix appended after the injected
            knowledge delta (e.g., task-specific prompt instructions).

    Returns:
        ``{"messages": [{"role": "user", "content": <prompt>}]}``
        ready for LangGraph state merging.  Returns an empty messages
        list if the receiver already knows everything.
    """
    receiver: str = state["current_receiver"]
    vault: Dict[str, str] = state["context_vault"]
    target_node_ids: List[str] = state.get("active_routing_nodes", [])

    # Wrap the in-state graph in the Ledger helper
    ledger = EpistemicLedger(state["epistemic_ledger"])

    # Compute delta
    unknown_nodes = ledger.get_unknown_nodes(receiver, target_node_ids)

    if not unknown_nodes:
        logger.info(
            "Router → '%s' already knows all %d target node(s). No injection.",
            receiver,
            len(target_node_ids),
        )
        return {"messages": []}

    # Build injection blocks
    delta_blocks: List[str] = []
    for node_id in unknown_nodes:
        text = vault.get(node_id, f"[Node '{node_id}' not found in vault]")
        delta_blocks.append(format_node_block(node_id, text))

    prompt = format_delta_prompt(delta_blocks, task_instructions)

    # Update ledger: receiver now HAS_READ these nodes
    ledger.mark_many_as_read(receiver, unknown_nodes)

    logger.info(
        "Router → injected %d node(s) into '%s's prompt (%d chars).",
        len(unknown_nodes),
        receiver,
        len(prompt),
    )

    return {"messages": [{"role": "user", "content": prompt}]}


def route_between_agents(
    state: AKGState,
    sender: str,
    receiver: str,
    target_nodes: List[str],
    task_instructions: str = "",
) -> Dict[str, list]:
    """
    Higher-level convenience: set sender/receiver/targets on state and
    invoke the router in one call.
    """
    state["current_sender"] = sender
    state["current_receiver"] = receiver
    state["active_routing_nodes"] = target_nodes
    return ledger_router_node(state, task_instructions=task_instructions)
