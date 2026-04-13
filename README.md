# 🧠 AKG-Local

**Agentic Knowledge Graph** — Kill context bloat in your local multi-agent LLM pipelines.

[![PyPI version](https://badge.fury.io/py/akg-local.svg)](https://pypi.org/project/akg-local/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

---

## What Is This?

When you build multi-agent pipelines (PM → Developer → QA), every agent exchange **bloats the context window** with redundant data. Agent B re-reads everything Agent A already sent. Modify one function and downstream agents silently break.

**AKG-Local fixes this.** It shatters your codebase into atomic nodes, tracks who has read what, and injects **only the delta** — what the receiving agent doesn't already know. Everything runs **100% locally** — local Neo4j, local models via Ollama/vLLM, no cloud dependency.

---

## Setup (5 Minutes)

### 1. Install the package

```bash
pip install akg-local langchain langgraph neo4j networkx
```

### 2. Start local Neo4j (Docker — no signup, no cloud)

```bash
docker run -d \
  --name akg-neo4j \
  -p 7687:7687 \
  -p 7474:7474 \
  -e NEO4J_AUTH=neo4j/password \
  neo4j
```

That's it. Neo4j runs at `localhost:7687`. You can browse it at [http://localhost:7474](http://localhost:7474).

### 3. Verify

```python
from akg_local import AKGLibrary

akg = AKGLibrary(neo4j_uri="bolt://localhost:7687", auth=("neo4j", "password"))
print("✅ Connected to local Neo4j")
akg.close()
```

---

## How It Works

```
Your Code / Docs
       │
       ▼
┌─────────────────┐
│  Ingestion Layer │  ← Shatters files into atomic nodes
│  (AST + Text)    │     (functions, classes, paragraphs)
└────────┬────────┘
         │
    ┌────┴────┐
    ▼         ▼
┌────────┐ ┌────────┐
│ Neo4j  │ │NetworkX│
│ (local)│ │(memory)│
│        │ │        │
│ Stores │ │ Tracks │
│ nodes +│ │ "who   │
│ deps   │ │ knows  │
│        │ │  what" │
└────┬───┘ └───┬────┘
     │         │
     └────┬────┘
          ▼
  ┌──────────────┐
  │  Epistemic   │  ← Diffs knowledge per agent
  │  Router      │     Injects ONLY the delta
  └──────────────┘
          │
     ┌────┴────┐
     ▼         ▼
  ┌─────┐  ┌─────┐
  │ PM  │  │ Dev │   ← Each agent gets a flat,
  └─────┘  └─────┘     minimal context window
```

**Two brains, one graph:**

| Brain | Where | What It Does |
|-------|-------|--------------|
| **Library** | Neo4j (local Docker) | Stores atomic node text + `DEPENDS_ON` edges |
| **Ledger** | NetworkX (in-memory) | Tracks `HAS_READ` edges — who knows what |

---

## Full Working Example: Local LangGraph Agent Pipeline

This example builds a **PM → Developer** pipeline using local models. The epistemic router ensures the Developer only receives context it hasn't seen yet.

```python
"""
Full local multi-agent pipeline with AKG epistemic routing.

Requirements:
    pip install akg-local langchain-community langgraph
    docker run -d -p 7687:7687 -p 7474:7474 -e NEO4J_AUTH=neo4j/password neo4j
"""

from akg_local import AKGLibrary, create_initial_state
from langgraph.graph import StateGraph, END
from langchain_community.llms import Ollama  # or any local model


# ── 1. Initialize AKG with local Neo4j ─────────────────────────
akg = AKGLibrary(
    neo4j_uri="bolt://localhost:7687",
    auth=("neo4j", "password"),
)

# ── 2. Create state and ingest your codebase ───────────────────
state = akg.create_state(agents=["pm", "developer", "qa"])

# Ingest a Python file — shatters into function/class/import nodes
nodes = akg.ingest_file("my_project/main.py", state=state)
print(f"Shattered into {len(nodes)} atomic nodes")

# You can also ingest raw text (requirements, specs, etc.)
spec_nodes = akg.ingest_text(
    "The system must handle 1000 RPS. Use Redis for caching. "
    "Authentication via JWT tokens.",
    source_name="requirements.md",
    state=state,
)

# ── 3. Define LangGraph nodes ──────────────────────────────────

def pm_node(state):
    """PM reviews the codebase and creates tasks."""
    # Route knowledge TO the PM (only nodes PM hasn't seen)
    all_node_ids = list(state["context_vault"].keys())
    result = akg.route(
        state,
        sender="system",
        receiver="pm",
        target_nodes=all_node_ids,
        task_instructions="Review this code and create a task list.",
    )
    return result


def developer_node(state):
    """Developer receives only what it doesn't already know."""
    all_node_ids = list(state["context_vault"].keys())
    result = akg.route(
        state,
        sender="pm",
        receiver="developer",
        target_nodes=all_node_ids,
        task_instructions="Implement the changes described above.",
    )
    # result["messages"] contains ONLY the delta — zero redundancy
    return result


def qa_node(state):
    """QA gets the same zero-loss treatment."""
    all_node_ids = list(state["context_vault"].keys())
    result = akg.route(
        state,
        sender="developer",
        receiver="qa",
        target_nodes=all_node_ids,
        task_instructions="Review and test the implementation.",
    )
    return result


# ── 4. Build the LangGraph pipeline ───────────────────────────

from akg_local.schema import AKGState

graph = StateGraph(AKGState)
graph.add_node("pm", pm_node)
graph.add_node("developer", developer_node)
graph.add_node("qa", qa_node)

graph.set_entry_point("pm")
graph.add_edge("pm", "developer")
graph.add_edge("developer", "qa")
graph.add_edge("qa", END)

pipeline = graph.compile()

# ── 5. Run it ──────────────────────────────────────────────────

final_state = pipeline.invoke(state)

# Check what happened:
from akg_local import EpistemicLedger
ledger = EpistemicLedger(final_state["epistemic_ledger"])
print(ledger.summary())
# → {'agents': ['pm', 'developer', 'qa'], 'total_nodes': 15, 'total_edges': 45}

akg.close()
```

---

## Token Savings In Action

```python
from akg_local import AKGLibrary

akg = AKGLibrary(neo4j_uri="bolt://localhost:7687", auth=("neo4j", "password"))
state = akg.create_state(agents=["pm", "dev"])

# Ingest a big file
nodes = akg.ingest_file("big_module.py", state=state)
target_ids = [n.id for n in nodes]

# First call: dev knows nothing → full injection
r1 = akg.route(state, "pm", "dev", target_ids)
print(f"First call:  {len(r1['messages'][0]['content'])} chars injected")

# Second call: dev already knows everything → ZERO injection
r2 = akg.route(state, "pm", "dev", target_ids)
print(f"Second call: {len(r2['messages'])} messages (empty!)")

# Modify one node → only that node + dependents get re-injected
akg.invalidate(target_ids[0], state, new_text="def updated(): pass")
r3 = akg.route(state, "pm", "dev", target_ids)
print(f"After edit:  {len(r3['messages'][0]['content'])} chars (only the delta!)")

akg.close()
```

**Output:**
```
First call:  4,832 chars injected
Second call: 0 messages (empty!)
After edit:  347 chars (only the delta!)
```

---

## Blast Radius: Auto-Fix Stale Context

When you change a function, downstream code silently breaks. AKG handles this:

```python
# fn_helper changed → fn_main depends on it → both get invalidated
akg.invalidate("fn_helper", state, new_text="def helper(): return 999")

# On next route, agents automatically re-read fn_helper AND fn_main
# No manual tracking needed — the graph handles it
```

---

## Agent Tools (Self-Service Graph Access)

Give your agents LangChain tools to query the graph autonomously:

```python
tools = akg.create_tools(state)
# Returns: [query_library, list_dependencies, list_dependents, update_node]

# Bind to your agent:
from langchain.agents import create_tool_calling_agent
agent = create_tool_calling_agent(llm, tools, prompt)
```

Agents can now:
- `query_library("fn_main")` — get connected node text
- `list_dependencies("fn_main")` — see what it depends on
- `list_dependents("fn_main")` — see what depends on it
- `update_node("fn_main", "new code...")` — update + auto-invalidate

---

## Environment Variables

Instead of passing config in code, use env vars:

```bash
export AKG_NEO4J_URI=bolt://localhost:7687
export AKG_NEO4J_USER=neo4j
export AKG_NEO4J_PASSWORD=password
export AKG_BLAST_DEPTH=3
```

```python
from akg_local import AKGConfig, AKGLibrary

config = AKGConfig.from_env()
akg = AKGLibrary(config=config)
```

---

## Development

```bash
git clone https://github.com/mashhoodsiddiqui/akg-local.git
cd akg-local
pip install -e ".[dev]"

# Tests (no Neo4j needed — fully mocked)
pytest

# Lint + type check
ruff check akg_local/
mypy akg_local/
```

---

## License

MIT — see [LICENSE](LICENSE).
