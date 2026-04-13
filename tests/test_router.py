"""Tests for akg_local.router — Epistemic Router (zero-loss diffing)."""

import pytest

from akg_local.ledger import EpistemicLedger
from akg_local.router import ledger_router_node, route_between_agents
from akg_local.schema import create_initial_state


class TestLedgerRouterNode:
    def test_injects_unknown_nodes(self):
        vault = {
            "fn_a": "def a(): return 1",
            "fn_b": "def b(): return 2",
            "fn_c": "def c(): return 3",
        }
        state = create_initial_state(vault=vault, agents=["pm", "dev"])
        state["current_receiver"] = "dev"
        state["active_routing_nodes"] = ["fn_a", "fn_b", "fn_c"]

        result = ledger_router_node(state)

        # All 3 nodes should be injected (dev knows nothing)
        assert len(result["messages"]) == 1
        content = result["messages"][0]["content"]
        assert "fn_a" in content
        assert "fn_b" in content
        assert "fn_c" in content

    def test_skips_known_nodes(self):
        vault = {
            "fn_a": "def a(): return 1",
            "fn_b": "def b(): return 2",
        }
        state = create_initial_state(vault=vault, agents=["dev"])
        ledger = EpistemicLedger(state["epistemic_ledger"])
        ledger.mark_as_read("dev", "fn_a")  # dev already knows fn_a

        state["current_receiver"] = "dev"
        state["active_routing_nodes"] = ["fn_a", "fn_b"]

        result = ledger_router_node(state)

        content = result["messages"][0]["content"]
        # Only fn_b should be injected
        assert "fn_b" in content
        assert "fn_a" not in content

    def test_all_known_returns_empty(self):
        vault = {"fn_a": "def a(): return 1"}
        state = create_initial_state(vault=vault, agents=["dev"])
        ledger = EpistemicLedger(state["epistemic_ledger"])
        ledger.mark_as_read("dev", "fn_a")

        state["current_receiver"] = "dev"
        state["active_routing_nodes"] = ["fn_a"]

        result = ledger_router_node(state)
        assert result["messages"] == []

    def test_updates_ledger_after_injection(self):
        vault = {"fn_a": "def a(): return 1", "fn_b": "def b(): return 2"}
        state = create_initial_state(vault=vault, agents=["dev"])

        state["current_receiver"] = "dev"
        state["active_routing_nodes"] = ["fn_a", "fn_b"]

        ledger_router_node(state)

        # After routing, dev should now know both
        ledger = EpistemicLedger(state["epistemic_ledger"])
        assert ledger.has_read("dev", "fn_a")
        assert ledger.has_read("dev", "fn_b")

    def test_second_call_is_empty(self):
        vault = {"fn_a": "def a(): return 1"}
        state = create_initial_state(vault=vault, agents=["dev"])

        state["current_receiver"] = "dev"
        state["active_routing_nodes"] = ["fn_a"]

        # First call injects
        r1 = ledger_router_node(state)
        assert len(r1["messages"]) == 1

        # Second call → already known → empty
        r2 = ledger_router_node(state)
        assert r2["messages"] == []

    def test_task_instructions_appended(self):
        vault = {"fn_a": "def a(): return 1"}
        state = create_initial_state(vault=vault, agents=["dev"])

        state["current_receiver"] = "dev"
        state["active_routing_nodes"] = ["fn_a"]

        result = ledger_router_node(state, task_instructions="Fix the bug.")
        content = result["messages"][0]["content"]
        assert "Fix the bug." in content


class TestRouteBetweenAgents:
    def test_convenience_wrapper(self):
        vault = {"fn_a": "def a(): return 1"}
        state = create_initial_state(vault=vault, agents=["pm", "dev"])

        result = route_between_agents(
            state, sender="pm", receiver="dev", target_nodes=["fn_a"],
        )

        assert len(result["messages"]) == 1
        assert state["current_sender"] == "pm"
        assert state["current_receiver"] == "dev"
