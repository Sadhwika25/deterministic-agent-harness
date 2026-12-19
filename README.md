# Deterministic Agent Harness

A lightweight, framework-free **agent execution runtime** in Python + FastAPI + SQLite that demonstrates how to make tool-calling agents **safe, validated, observable, and deterministic**.

## Problem Statement
Naive LLM agents can get stuck in infinite tool-calling loops, pass invalid arguments into functions, or lose all progress when a process crashes. This harness wraps tool execution inside a strict state machine with guardrails and persistent step history.

## Execution Flow

```text
POST /runs
   │
   ▼
for step in 1..max_steps:
   ├─ 1. PLAN        -> Choose next ToolCall (or finish)
   ├─ 2. LOOP CHECK  -> Abort if exact tool + args already executed
   ├─ 3. VALIDATE    -> Verify tool exists & args match Pydantic schema
   ├─ 4. TOOL_CALL   -> Run safe Python tool
   └─ 5. OBSERVE     -> Persist step trace to SQLite
```

## Key Design Decisions & Trade-offs
- **No heavy agent framework:** Writing the ~150-line loop directly makes failure handling, loop detection, and state persistence transparent and easy to debug.
- **SQLite vs. PostgreSQL:** SQLite keeps local setup zero-dependency; `RunStore` isolates DB queries so swapping to PostgreSQL for multi-instance production is straightforward.
- **Signature-based loop detection:** Hashing/serializing `(tool_name, sorted args)` catches repeated identical calls in O(1) time without extra LLM tokens.

## Run Locally (Using `uv`)

```bash
uv venv
uv pip install -r requirements.txt
.venv\Scripts\uvicorn main:app --reload
```

Open interactive API docs at `http://127.0.0.1:8000/docs`.

## Run Tests

```bash
.venv\Scripts\python -m pytest -v
```
