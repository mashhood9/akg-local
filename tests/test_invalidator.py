"""Tests for akg_local.invalidator — Blast Radius Invalidation.

Since the invalidator depends on a live Neo4j instance, these tests
mock the AKGLibraryGraph.traverse_blast_radius method.
"""

from unittest.mock import MagicMock

import pytest

from akg_local.invalidator import calculate_blast_radius_and_reset
from akg_local.ledger import EpistemicLedger
from akg_local.schema import create_initial_state


def _make_state_with_reads():
    """
    Create a state where:
      - pm has read fn_a, fn_b, fn_c
      - dev has read fn_a, fn_b
      - qa has read fn_a
    """
    vault = {
        "fn_a": "def a(): return 1",
        "fn_b": "def b(): return a()+1",
        "fn_c": "def c(): return b()+1",
        "fn_d": "def d(): return b()*2",
    }
    state = create_initial_state(vault=vault, agents=["pm", "dev", "qa"])
    ledger = EpistemicLedger(state["epistemic_ledger"])
    ledger.mark_many_as_read("pm", ["fn_a", "fn_b", "fn_c"])
    ledger.mark_many_as_read("dev", ["fn_a", "fn_b"])
    ledger.mark_as_read("qa", "fn_a")
    return state


class TestBlastRadiusInvalidation:
    def test_severs_edges_for_impacted_nodes(self):
        state = _make_state_with_reads()
        ledger = EpistemicLedger(state["epistemic_ledger"])

        # Before: pm knows fn_b, fn_c; dev knows fn_b
        assert ledger.has_read("pm", "fn_b")
        assert ledger.has_read("pm", "fn_c")
        assert ledger.has_read("dev", "fn_b")

        # Mock: when fn_a changes, fn_b and fn_c are impacted
        mock_graph = MagicMock()
        mock_graph.traverse_blast_radius.return_value = ["fn_b", "fn_c"]

        state = calculate_blast_radius_and_reset(
            "fn_a", state, mock_graph, depth=3,
        )

        # After: pm and dev have forgotten fn_b and fn_c
        assert not ledger.has_read("pm", "fn_b")
        assert not ledger.has_read("pm", "fn_c")
        assert not ledger.has_read("dev", "fn_b")
        # fn_a itself is also reset
        assert not ledger.has_read("pm", "fn_a")

    def test_no_dependents_is_noop(self):
        state = _make_state_with_reads()
        ledger = EpistemicLedger(state["epistemic_ledger"])

        mock_graph = MagicMock()
        mock_graph.traverse_blast_radius.return_value = []

        state = calculate_blast_radius_and_reset(
            "fn_a", state, mock_graph, depth=3,
        )

        # Nothing changed (except fn_a is NOT in impacted_nodes, so it stays)
        assert ledger.has_read("pm", "fn_a")
        assert ledger.has_read("pm", "fn_b")

    def test_preserves_unrelated_edges(self):
        state = _make_state_with_reads()
        ledger = EpistemicLedger(state["epistemic_ledger"])

        mock_graph = MagicMock()
        mock_graph.traverse_blast_radius.return_value = ["fn_c"]

        calculate_blast_radius_and_reset("fn_b", state, mock_graph)

        # fn_c forgotten, but fn_a and fn_b untouched for pm
        assert not ledger.has_read("pm", "fn_c")
        assert ledger.has_read("pm", "fn_a")
        # fn_b itself is reset (the modified node)
        assert not ledger.has_read("pm", "fn_b")

    def test_qa_unaffected_if_never_read_impacted(self):
        state = _make_state_with_reads()
        ledger = EpistemicLedger(state["epistemic_ledger"])

        mock_graph = MagicMock()
        mock_graph.traverse_blast_radius.return_value = ["fn_b", "fn_c"]

        calculate_blast_radius_and_reset("fn_a", state, mock_graph)

        # qa only ever read fn_a (which gets reset as the modified node)
        assert not ledger.has_read("qa", "fn_a")
        # But fn_b/fn_c — qa never had them, so no change there
        assert not ledger.has_read("qa", "fn_b")
