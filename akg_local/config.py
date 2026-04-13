"""
akg_local.config
~~~~~~~~~~~~~~~~

Centralised configuration for the AKG library.

Supports construction via keyword arguments, a dict, or environment
variables (``AKG_NEO4J_URI``, ``AKG_NEO4J_USER``, ``AKG_NEO4J_PASSWORD``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass
class AKGConfig:
    """
    Configuration object for the AKG runtime.

    Attributes:
        neo4j_uri: Bolt URI for the Neo4j instance.
        neo4j_user: Neo4j authentication user.
        neo4j_password: Neo4j authentication password.
        blast_radius_depth: Maximum hops for blast-radius traversal.
        database: Neo4j database name (``None`` → default database).
    """

    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "password"
    blast_radius_depth: int = 3
    database: Optional[str] = None

    # ── Convenience Properties ──────────────────────────────────────

    @property
    def neo4j_auth(self) -> Tuple[str, str]:
        """Return ``(user, password)`` tuple for the Neo4j driver."""
        return (self.neo4j_user, self.neo4j_password)

    # ── Factory Methods ─────────────────────────────────────────────

    @classmethod
    def from_env(cls) -> "AKGConfig":
        """
        Build config from environment variables.

        Environment Variables:
            ``AKG_NEO4J_URI``        — defaults to ``bolt://localhost:7687``
            ``AKG_NEO4J_USER``       — defaults to ``neo4j``
            ``AKG_NEO4J_PASSWORD``   — defaults to ``password``
            ``AKG_BLAST_DEPTH``      — defaults to ``3``
            ``AKG_NEO4J_DATABASE``   — defaults to ``None``
        """
        return cls(
            neo4j_uri=os.getenv("AKG_NEO4J_URI", "bolt://localhost:7687"),
            neo4j_user=os.getenv("AKG_NEO4J_USER", "neo4j"),
            neo4j_password=os.getenv("AKG_NEO4J_PASSWORD", "password"),
            blast_radius_depth=int(os.getenv("AKG_BLAST_DEPTH", "3")),
            database=os.getenv("AKG_NEO4J_DATABASE"),
        )

    @classmethod
    def from_dict(cls, d: dict) -> "AKGConfig":
        """Build config from a plain dictionary (ignores unknown keys)."""
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in known})
