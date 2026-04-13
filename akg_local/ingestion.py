"""
akg_local.ingestion
~~~~~~~~~~~~~~~~~~~

The **Ingestion Layer** — shatters documents and source files into
atomic ``AtomicNode`` instances before they enter the knowledge graph.

Supported ingesters:
    * ``PythonIngester``  — AST-based; extracts functions, classes,
      methods, imports, and module docstrings.
    * ``TextIngester``    — paragraph-based splitting for plaintext,
      Markdown, and requirements files.
    * ``ingest_file``     — auto-selects the right ingester by extension.
"""

from __future__ import annotations

import ast
import logging
import os
import textwrap
from abc import ABC, abstractmethod
from typing import Dict, List, Optional

from .schema import AtomicNode, AKGState, NodeType
from .utils import slugify, split_paragraphs, stable_id

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class BaseIngester(ABC):
    """Abstract base for all ingesters."""

    @abstractmethod
    def ingest(self, content: str, source_file: str = "") -> List[AtomicNode]:
        """Shatter *content* into a list of ``AtomicNode`` objects."""
        ...


# ---------------------------------------------------------------------------
# Python AST Ingester
# ---------------------------------------------------------------------------

class PythonIngester(BaseIngester):
    """
    Parse a Python source string via ``ast`` and emit one node per
    top-level function, class (+ methods), import block, and module
    docstring.

    Dependency inference:
        * A function that calls another function in the same file
          gets a ``DEPENDS_ON`` edge.
        * Methods depend on their enclosing class node.
    """

    def ingest(self, content: str, source_file: str = "") -> List[AtomicNode]:
        tree = ast.parse(content)
        lines = content.splitlines(keepends=True)
        nodes: List[AtomicNode] = []
        # Track top-level function names for dependency inference
        fn_names: Dict[str, str] = {}  # func_name → node_id

        for item in ast.iter_child_nodes(tree):
            # ── Module docstring ────────────────────────────────────
            if (
                isinstance(item, ast.Expr)
                and isinstance(item.value, (ast.Constant,))
                and isinstance(item.value.value, str)
            ):
                nid = stable_id(item.value.value, prefix="doc")
                nodes.append(AtomicNode(
                    id=nid,
                    text=item.value.value,
                    node_type=NodeType.MODULE_DOCSTRING,
                    source_file=source_file,
                ))
                continue

            # ── Import / ImportFrom ─────────────────────────────────
            if isinstance(item, (ast.Import, ast.ImportFrom)):
                text = self._extract_source(lines, item)
                nid = stable_id(text, prefix="imp")
                nodes.append(AtomicNode(
                    id=nid,
                    text=text,
                    node_type=NodeType.IMPORT,
                    source_file=source_file,
                ))
                continue

            # ── Functions ───────────────────────────────────────────
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                text = self._extract_source(lines, item)
                nid = stable_id(text, prefix=f"fn_{slugify(item.name)}")
                fn_names[item.name] = nid
                nodes.append(AtomicNode(
                    id=nid,
                    text=text,
                    node_type=NodeType.FUNCTION,
                    source_file=source_file,
                    metadata={"name": item.name},
                ))
                continue

            # ── Classes + Methods ───────────────────────────────────
            if isinstance(item, ast.ClassDef):
                class_text = self._extract_source(lines, item)
                class_nid = stable_id(class_text, prefix=f"cls_{slugify(item.name)}")
                nodes.append(AtomicNode(
                    id=class_nid,
                    text=class_text,
                    node_type=NodeType.CLASS,
                    source_file=source_file,
                    metadata={"name": item.name},
                ))
                # Extract methods
                for child in ast.iter_child_nodes(item):
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        mtd_text = self._extract_source(lines, child)
                        mtd_nid = stable_id(
                            mtd_text,
                            prefix=f"mtd_{slugify(item.name)}_{slugify(child.name)}",
                        )
                        nodes.append(AtomicNode(
                            id=mtd_nid,
                            text=mtd_text,
                            node_type=NodeType.METHOD,
                            source_file=source_file,
                            metadata={"class": item.name, "name": child.name},
                            depends_on=[class_nid],
                        ))

        # ── Intra-file dependency inference ─────────────────────────
        self._infer_call_dependencies(tree, nodes, fn_names)

        logger.info(
            "Python ingestion of '%s' produced %d nodes.", source_file, len(nodes),
        )
        return nodes

    # ── Private helpers ─────────────────────────────────────────────

    @staticmethod
    def _extract_source(lines: List[str], node: ast.AST) -> str:
        """Extract source text for an AST node using line numbers."""
        start = node.lineno - 1
        end = getattr(node, "end_lineno", node.lineno)
        return "".join(lines[start:end]).rstrip()

    @staticmethod
    def _infer_call_dependencies(
        tree: ast.AST,
        nodes: List[AtomicNode],
        fn_names: Dict[str, str],
    ) -> None:
        """
        Walk the AST a second time: if function A calls function B
        (both top-level in the same file), add B's node ID to A's
        ``depends_on``.
        """
        node_by_id: Dict[str, AtomicNode] = {n.id: n for n in nodes}
        for fn_node in ast.walk(tree):
            if not isinstance(fn_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            caller_name = fn_node.name
            caller_nid = fn_names.get(caller_name)
            if not caller_nid:
                continue
            for child in ast.walk(fn_node):
                if isinstance(child, ast.Call):
                    callee_name = None
                    if isinstance(child.func, ast.Name):
                        callee_name = child.func.id
                    elif isinstance(child.func, ast.Attribute):
                        callee_name = child.func.attr
                    if callee_name and callee_name in fn_names:
                        dep_nid = fn_names[callee_name]
                        if dep_nid != caller_nid:
                            caller_node = node_by_id.get(caller_nid)
                            if caller_node and dep_nid not in caller_node.depends_on:
                                caller_node.depends_on.append(dep_nid)


# ---------------------------------------------------------------------------
# Text / Markdown Ingester
# ---------------------------------------------------------------------------

class TextIngester(BaseIngester):
    """
    Split plaintext or Markdown content by blank-line boundaries.

    Each paragraph becomes a ``PARAGRAPH`` node.  Sequential
    ``DEPENDS_ON`` edges are added (paragraph N depends on N-1) to
    preserve reading order.
    """

    def ingest(self, content: str, source_file: str = "") -> List[AtomicNode]:
        paragraphs = split_paragraphs(content)
        nodes: List[AtomicNode] = []
        prev_id: Optional[str] = None
        for i, para in enumerate(paragraphs):
            nid = stable_id(para, prefix=f"para_{i}")
            deps = [prev_id] if prev_id else []
            nodes.append(AtomicNode(
                id=nid,
                text=para,
                node_type=NodeType.PARAGRAPH,
                source_file=source_file,
                metadata={"index": i},
                depends_on=deps,
            ))
            prev_id = nid
        logger.info(
            "Text ingestion of '%s' produced %d nodes.", source_file, len(nodes),
        )
        return nodes


# ---------------------------------------------------------------------------
# Convenience
# ---------------------------------------------------------------------------

# Mapping of file extensions → ingester classes
_INGESTER_MAP: Dict[str, type] = {
    ".py": PythonIngester,
    ".txt": TextIngester,
    ".md": TextIngester,
    ".rst": TextIngester,
}


def ingest_file(
    filepath: str,
    ingester: Optional[BaseIngester] = None,
) -> List[AtomicNode]:
    """
    Read *filepath* from disk, auto-select an ingester (or use the one
    provided), and return the shattered ``AtomicNode`` list.
    """
    with open(filepath, "r", encoding="utf-8") as fh:
        content = fh.read()

    if ingester is None:
        ext = os.path.splitext(filepath)[1].lower()
        ingester_cls = _INGESTER_MAP.get(ext, TextIngester)
        ingester = ingester_cls()

    return ingester.ingest(content, source_file=filepath)


def ingest_to_vault(
    nodes: List[AtomicNode],
    state: AKGState,
) -> AKGState:
    """
    Load a list of nodes into the state's ``context_vault``.

    Does **not** touch Neo4j — call this together with
    ``AKGLibraryGraph.store_nodes`` for full dual-brain ingestion.
    """
    vault = state.get("context_vault", {})
    for node in nodes:
        vault[node.id] = node.text
    state["context_vault"] = vault
    return state
