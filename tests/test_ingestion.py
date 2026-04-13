"""Tests for akg_local.ingestion — Python and Text ingesters."""

import textwrap

import pytest

from akg_local.ingestion import PythonIngester, TextIngester, ingest_to_vault
from akg_local.schema import NodeType, create_initial_state


class TestPythonIngester:
    SAMPLE_CODE = textwrap.dedent('''\
        """Module docstring."""

        import os
        from pathlib import Path

        def helper():
            return 42

        def main():
            return helper() + 1

        class MyClass:
            def method_a(self):
                pass
    ''')

    def test_produces_nodes(self):
        ingester = PythonIngester()
        nodes = ingester.ingest(self.SAMPLE_CODE, source_file="sample.py")
        assert len(nodes) > 0

    def test_extracts_functions(self):
        ingester = PythonIngester()
        nodes = ingester.ingest(self.SAMPLE_CODE, source_file="sample.py")
        fn_nodes = [n for n in nodes if n.node_type == NodeType.FUNCTION]
        fn_names = [n.metadata.get("name") for n in fn_nodes]
        assert "helper" in fn_names
        assert "main" in fn_names

    def test_extracts_class(self):
        ingester = PythonIngester()
        nodes = ingester.ingest(self.SAMPLE_CODE, source_file="sample.py")
        cls_nodes = [n for n in nodes if n.node_type == NodeType.CLASS]
        assert len(cls_nodes) == 1
        assert cls_nodes[0].metadata["name"] == "MyClass"

    def test_extracts_methods(self):
        ingester = PythonIngester()
        nodes = ingester.ingest(self.SAMPLE_CODE, source_file="sample.py")
        mtd_nodes = [n for n in nodes if n.node_type == NodeType.METHOD]
        assert len(mtd_nodes) == 1
        assert mtd_nodes[0].metadata["name"] == "method_a"
        # Method depends on its class
        assert len(mtd_nodes[0].depends_on) == 1

    def test_extracts_imports(self):
        ingester = PythonIngester()
        nodes = ingester.ingest(self.SAMPLE_CODE, source_file="sample.py")
        imp_nodes = [n for n in nodes if n.node_type == NodeType.IMPORT]
        assert len(imp_nodes) >= 1

    def test_extracts_module_docstring(self):
        ingester = PythonIngester()
        nodes = ingester.ingest(self.SAMPLE_CODE, source_file="sample.py")
        doc_nodes = [n for n in nodes if n.node_type == NodeType.MODULE_DOCSTRING]
        assert len(doc_nodes) == 1
        assert "Module docstring" in doc_nodes[0].text

    def test_infers_call_dependencies(self):
        ingester = PythonIngester()
        nodes = ingester.ingest(self.SAMPLE_CODE, source_file="sample.py")
        main_node = next(
            n for n in nodes
            if n.node_type == NodeType.FUNCTION and n.metadata.get("name") == "main"
        )
        helper_node = next(
            n for n in nodes
            if n.node_type == NodeType.FUNCTION and n.metadata.get("name") == "helper"
        )
        assert helper_node.id in main_node.depends_on

    def test_source_file_set(self):
        ingester = PythonIngester()
        nodes = ingester.ingest(self.SAMPLE_CODE, source_file="sample.py")
        for node in nodes:
            assert node.source_file == "sample.py"


class TestTextIngester:
    SAMPLE_TEXT = textwrap.dedent("""\
        This is the first paragraph.
        It has two lines.

        This is the second paragraph.

        And this is the third.
    """)

    def test_produces_nodes(self):
        ingester = TextIngester()
        nodes = ingester.ingest(self.SAMPLE_TEXT, source_file="doc.md")
        assert len(nodes) == 3

    def test_all_paragraph_type(self):
        ingester = TextIngester()
        nodes = ingester.ingest(self.SAMPLE_TEXT, source_file="doc.md")
        for node in nodes:
            assert node.node_type == NodeType.PARAGRAPH

    def test_sequential_dependencies(self):
        ingester = TextIngester()
        nodes = ingester.ingest(self.SAMPLE_TEXT)
        # First node has no deps
        assert nodes[0].depends_on == []
        # Second depends on first
        assert nodes[1].depends_on == [nodes[0].id]
        # Third depends on second
        assert nodes[2].depends_on == [nodes[1].id]

    def test_preserves_content(self):
        ingester = TextIngester()
        nodes = ingester.ingest(self.SAMPLE_TEXT)
        assert "first paragraph" in nodes[0].text
        assert "second paragraph" in nodes[1].text


class TestIngestToVault:
    def test_loads_vault(self, sample_nodes):
        state = create_initial_state()
        ingest_to_vault(sample_nodes, state)
        vault = state["context_vault"]
        assert len(vault) == 5
        assert "fn_a" in vault
        assert vault["fn_a"] == "def fn_a():\n    return 1"
