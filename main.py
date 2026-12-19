"""
main.py
-------
Tiny FastAPI server exposing our deterministic agent harness:
- GET  /health         -> Check service is running
- POST /runs           -> Start a deterministic agent run & save every step to SQLite
- GET  /runs/{run_id}  -> Inspect the persisted step-by-step execution trace
"""

from fastapi import FastAPI, HTTPException

from agent.harness import run_agent
from agent.schemas import RunRequest, RunResult
from agent.store import RunStore

app = FastAPI(
    title="Deterministic Agent Harness",
    description="Simple agent runtime with Pydantic tool validation, loop detection, max-step guard, and SQLite state persistence.",
    version="1.0.0",
)

store = RunStore(db_path="agent_runs.db")


@app.get("/health")
def health():
    return {"status": "ok", "storage": "sqlite"}


@app.post("/runs", response_model=RunResult)
def create_run(req: RunRequest):
    return run_agent(
        task=req.task,
        store=store,
        max_steps=req.max_steps,
        simulate_loop=req.simulate_loop,
        simulate_bad_tool=req.simulate_bad_tool,
    )


@app.get("/runs/{run_id}", response_model=RunResult)
def get_run(run_id: str):
    data = store.get_run(run_id)
    if data is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    return data
