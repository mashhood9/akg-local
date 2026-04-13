"""
Test fixtures for akg_local.

These fixtures provide mock Neo4j drivers and pre-built states so
tests can run entirely in-memory without a live database.
"""

import pytest
import networkx as nx

from akg_local.schema import AKGState, AtomicNode, NodeType, create_initial_state
from akg_local.config import AKGConfig
from akg_local.ledger import EpistemicLedger


@pytest.fixture
def config():
    """A test config (never actually connects)."""
    return AKGConfig(
        neo4j_uri="bolt://localhost:7687",
        neo4j_user="neo4j",
        neo4j_password="test",
        blast_radius_depth=3,
    )


@pytest.fixture
def empty_state():
    """A fresh AKGState with no data."""
    return create_initial_state()


@pytest.fixture
def state_with_agents():
    """A state with three pre-registered agents."""
    return create_initial_state(agents=["pm", "dev", "qa"])


@pytest.fixture
def populated_state():
    """
    A state with three agents and a vault containing five nodes.

    Node dependency chain:
        fn_c -> fn_b -> fn_a
        fn_d -> fn_b
        fn_e (independent)
    """
    vault = {
        "fn_a": "def fn_a():\n    return 1",
        "fn_b": "def fn_b():\n    return fn_a() + 1",
        "fn_c": "def fn_c():\n    return fn_b() + 1",
        "fn_d": "def fn_d():\n    return fn_b() * 2",
        "fn_e": "def fn_e():\n    return 42",
    }
    state = create_initial_state(vault=vault, agents=["pm", "dev", "qa"])
    return state


@pytest.fixture
def ledger():
    """A fresh EpistemicLedger."""
    return EpistemicLedger()


@pytest.fixture
def sample_nodes():
    """A list of five AtomicNode objects with dependency chain."""
    fn_a = AtomicNode(
        id="fn_a", text="def fn_a():\n    return 1",
        node_type=NodeType.FUNCTION, source_file="test.py",
    )
    fn_b = AtomicNode(
        id="fn_b", text="def fn_b():\n    return fn_a() + 1",
        node_type=NodeType.FUNCTION, source_file="test.py",
        depends_on=["fn_a"],
    )
    fn_c = AtomicNode(
        id="fn_c", text="def fn_c():\n    return fn_b() + 1",
        node_type=NodeType.FUNCTION, source_file="test.py",
        depends_on=["fn_b"],
    )
    fn_d = AtomicNode(
        id="fn_d", text="def fn_d():\n    return fn_b() * 2",
        node_type=NodeType.FUNCTION, source_file="test.py",
        depends_on=["fn_b"],
    )
    fn_e = AtomicNode(
        id="fn_e", text="def fn_e():\n    return 42",
        node_type=NodeType.FUNCTION, source_file="test.py",
    )
    return [fn_a, fn_b, fn_c, fn_d, fn_e]
