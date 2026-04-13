"""
akg_local.utils
~~~~~~~~~~~~~~~

Shared helpers and small utilities used across the AKG library.
"""

from __future__ import annotations

import hashlib
import re
import textwrap
from typing import List


def stable_id(text: str, prefix: str = "node") -> str:
    """
    Deterministic node ID derived from content hash.

    Useful when you want the *same* text to always map to the *same*
    node ID (e.g. for idempotent ingestion).
    """
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]
    return f"{prefix}_{digest}"


def slugify(name: str) -> str:
    """
    Convert ``name`` into a safe, lowercase slug suitable for a node ID.

    >>> slugify("MyHelperClass")
    'my_helper_class'
    """
    # Insert underscore before uppercase letters
    s = re.sub(r"(?<=[a-z0-9])([A-Z])", r"_\1", name)
    # Replace non-alphanum with underscore and collapse
    s = re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")
    return s


def split_paragraphs(text: str) -> List[str]:
    """
    Split *text* on blank-line boundaries, returning non-empty
    paragraphs with leading/trailing whitespace trimmed.
    """
    paragraphs = re.split(r"\n\s*\n", text)
    return [p.strip() for p in paragraphs if p.strip()]


def truncate(text: str, max_chars: int = 200) -> str:
    """Return a truncated preview of *text* for logging."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "…"


def format_node_block(node_id: str, text: str) -> str:
    """Format a node for prompt injection."""
    return f"--- Node {node_id} ---\n{text}"


def format_delta_prompt(
    delta_blocks: List[str],
    task_instructions: str = "",
) -> str:
    """
    Assemble the prompt that the epistemic router injects.

    Parameters:
        delta_blocks: List of already-formatted node blocks.
        task_instructions: Optional task suffix appended after the
            knowledge delta.
    """
    body = "\n\n".join(delta_blocks)
    if task_instructions:
        body += f"\n\n{task_instructions}"
    return body
