"""Tests for akg_local.ledger — Brain 2 (Epistemic Ledger)."""

import pytest

from akg_local.ledger import EpistemicLedger


class TestRegistration:
    def test_register_agent(self, ledger):
        ledger.register_agent("pm")
        assert "pm" in ledger.agents

    def test_double_register(self, ledger):
        ledger.register_agent("dev")
        ledger.register_agent("dev")
        assert ledger.agents.count("dev") == 1


class TestReadTracking:
    def test_mark_and_check(self, ledger):
        ledger.mark_as_read("pm", "fn_a")
        assert ledger.has_read("pm", "fn_a")
        assert not ledger.has_read("pm", "fn_b")

    def test_mark_many(self, ledger):
        ledger.mark_many_as_read("dev", ["fn_a", "fn_b", "fn_c"])
        assert ledger.has_read("dev", "fn_a")
        assert ledger.has_read("dev", "fn_b")
        assert ledger.has_read("dev", "fn_c")

    def test_auto_registers_agent(self, ledger):
        ledger.mark_as_read("qa", "fn_x")
        assert "qa" in ledger.agents


class TestKnowledgeQueries:
    def test_get_known_nodes(self, ledger):
        ledger.mark_many_as_read("pm", ["fn_a", "fn_b"])
        known = ledger.get_known_nodes("pm")
        assert set(known) == {"fn_a", "fn_b"}

    def test_get_known_nodes_unknown_agent(self, ledger):
        assert ledger.get_known_nodes("nobody") == []

    def test_get_unknown_nodes(self, ledger):
        ledger.mark_as_read("dev", "fn_a")
        unknown = ledger.get_unknown_nodes("dev", ["fn_a", "fn_b", "fn_c"])
        assert unknown == ["fn_b", "fn_c"]

    def test_all_known_returns_empty(self, ledger):
        ledger.mark_many_as_read("dev", ["fn_a", "fn_b"])
        unknown = ledger.get_unknown_nodes("dev", ["fn_a", "fn_b"])
        assert unknown == []


class TestKnowledgeReset:
    def test_reset_knowledge_for_agent(self, ledger):
        ledger.mark_many_as_read("pm", ["fn_a", "fn_b", "fn_c"])
        removed = ledger.reset_knowledge("pm", ["fn_b", "fn_c"])
        assert removed == 2
        assert ledger.has_read("pm", "fn_a")
        assert not ledger.has_read("pm", "fn_b")
        assert not ledger.has_read("pm", "fn_c")

    def test_reset_all_knowledge(self, ledger):
        ledger.mark_many_as_read("pm", ["fn_a", "fn_b"])
        ledger.mark_many_as_read("dev", ["fn_a", "fn_b"])
        removed = ledger.reset_all_knowledge(["fn_b"])
        assert removed == 2
        assert ledger.has_read("pm", "fn_a")
        assert not ledger.has_read("pm", "fn_b")
        assert not ledger.has_read("dev", "fn_b")

    def test_reset_node_completely(self, ledger):
        ledger.mark_as_read("pm", "fn_x")
        ledger.mark_as_read("dev", "fn_x")
        ledger.mark_as_read("qa", "fn_x")
        removed = ledger.reset_node_completely("fn_x")
        assert removed == 3
        assert not ledger.has_read("pm", "fn_x")
        assert not ledger.has_read("dev", "fn_x")
        assert not ledger.has_read("qa", "fn_x")

    def test_reset_nonexistent_node(self, ledger):
        assert ledger.reset_node_completely("ghost") == 0


class TestSummary:
    def test_summary_shape(self, ledger):
        ledger.mark_many_as_read("pm", ["fn_a", "fn_b"])
        ledger.mark_as_read("dev", "fn_a")
        s = ledger.summary()
        assert set(s["agents"]) == {"pm", "dev"}
        assert s["total_nodes"] == 2    # fn_a, fn_b
        assert s["total_edges"] == 3    # pm->a, pm->b, dev->a
