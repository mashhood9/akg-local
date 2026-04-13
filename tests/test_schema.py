"""Tests for akg_local.schema."""

from akg_local.schema import (
    AKGState,
    AtomicNode,
    EdgeRelation,
    NodeType,
    create_initial_state,
)


class TestNodeType:
    def test_values(self):
        assert NodeType.FUNCTION.value == "function"
        assert NodeType.CLASS.value == "class"
        assert NodeType.PARAGRAPH.value == "paragraph"
        assert NodeType.CUSTOM.value == "custom"

    def test_is_string_enum(self):
        assert isinstance(NodeType.FUNCTION, str)
        assert NodeType.FUNCTION == "function"


class TestEdgeRelation:
    def test_values(self):
        assert EdgeRelation.DEPENDS_ON.value == "DEPENDS_ON"
        assert EdgeRelation.HAS_READ.value == "HAS_READ"


class TestAtomicNode:
    def test_creation(self):
        node = AtomicNode(
            id="fn_test",
            text="def test(): pass",
            node_type=NodeType.FUNCTION,
            source_file="test.py",
        )
        assert node.id == "fn_test"
        assert node.text == "def test(): pass"
        assert node.node_type == NodeType.FUNCTION
        assert node.source_file == "test.py"
        assert node.depends_on == []
        assert node.metadata == {}

    def test_generate_id(self):
        id1 = AtomicNode.generate_id("fn")
        id2 = AtomicNode.generate_id("fn")
        assert id1.startswith("fn_")
        assert id2.startswith("fn_")
        assert id1 != id2  # Unique

    def test_depends_on(self):
        node = AtomicNode(
            id="fn_b",
            text="def b(): return a()",
            node_type=NodeType.FUNCTION,
            depends_on=["fn_a"],
        )
        assert node.depends_on == ["fn_a"]


class TestCreateInitialState:
    def test_empty(self):
        state = create_initial_state()
        assert state["context_vault"] == {}
        assert state["messages"] == []
        assert state["current_sender"] == ""
        assert state["current_receiver"] == ""
        assert state["active_routing_nodes"] == []

    def test_with_agents(self):
        state = create_initial_state(agents=["pm", "dev"])
        ledger = state["epistemic_ledger"]
        assert "pm" in ledger.nodes
        assert "dev" in ledger.nodes
        assert ledger.nodes["pm"]["kind"] == "agent"

    def test_with_vault(self):
        vault = {"node_1": "hello", "node_2": "world"}
        state = create_initial_state(vault=vault)
        assert state["context_vault"] == vault
