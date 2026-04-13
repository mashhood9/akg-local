"""
AKG-Local Quick Start
~~~~~~~~~~~~~~~~~~~~~

This example demonstrates the full AKG workflow:
1. Ingesting a Python file into atomic nodes
2. Routing knowledge between agents (zero-loss diffing)
3. Blast radius invalidation when a node changes

Prerequisites:
    pip install akg-local
    docker run -d -p 7687:7687 -p 7474:7474 -e NEO4J_AUTH=neo4j/password neo4j
"""

from akg_local import AKGLibrary


def main():
    # ── 1. Connect ──────────────────────────────────────────────
    akg = AKGLibrary(
        neo4j_uri="bolt://localhost:7687",
        auth=("neo4j", "password"),
    )

    # ── 2. Create pipeline state ────────────────────────────────
    state = akg.create_state(agents=["pm", "dev", "qa"])

    # ── 3. Ingest a file ────────────────────────────────────────
    # This shatters the file into atomic nodes (functions, classes,
    # imports) and stores them in both Neo4j and the in-memory vault.
    nodes = akg.ingest_file("examples/sample_code.py", state=state)
    print(f"✓ Ingested {len(nodes)} atomic nodes:")
    for node in nodes:
        print(f"  [{node.node_type.value}] {node.id} — {node.text[:50]}...")

    # ── 4. Route knowledge PM → Dev ─────────────────────────────
    # The epistemic router injects ONLY what Dev hasn't seen yet.
    target_ids = [n.id for n in nodes]
    result = akg.route(
        state,
        sender="pm",
        receiver="dev",
        target_nodes=target_ids,
        task_instructions="Implement the helper function properly.",
    )
    print(f"\n✓ First routing to Dev: {len(result['messages'])} message(s)")
    if result["messages"]:
        print(f"  Prompt length: {len(result['messages'][0]['content'])} chars")

    # ── 5. Route again — zero redundancy ────────────────────────
    result2 = akg.route(
        state,
        sender="pm",
        receiver="dev",
        target_nodes=target_ids,
    )
    print(f"✓ Second routing to Dev: {len(result2['messages'])} message(s)")
    print("  → Dev already knows everything — zero injection! 🎯")

    # ── 6. Blast radius invalidation ────────────────────────────
    # Simulate a code change: update fn_a → all downstream forgotten
    modified_id = nodes[0].id if nodes else "fn_a"
    akg.invalidate(
        modified_id,
        state,
        new_text="def fn_a():\n    return 999  # CHANGED",
    )
    print(f"\n✓ Invalidated '{modified_id}' — downstream agents forced to forget.")

    # ── 7. Re-route after invalidation ──────────────────────────
    result3 = akg.route(
        state,
        sender="pm",
        receiver="dev",
        target_nodes=target_ids,
    )
    print(f"✓ Post-invalidation routing: {len(result3['messages'])} message(s)")
    print("  → Stale nodes automatically re-injected! 🔄")

    # ── 8. Agent tools ──────────────────────────────────────────
    tools = akg.create_tools(state)
    print(f"\n✓ Created {len(tools)} LangChain tools for agents:")
    for t in tools:
        print(f"  • {t.name}: {t.description[:60]}...")

    akg.close()
    print("\n✅ Done!")


if __name__ == "__main__":
    main()
