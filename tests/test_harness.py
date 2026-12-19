"""
test_harness.py
---------------
Automated tests proving every safety & persistence feature works:
1. Successful multi-step run completes and persists to SQLite
2. Duplicate tool call triggers loop detection and stops safely
3. Invalid tool argument is caught by Pydantic validation before execution
4. max_steps guard stops runaway runs
5. GET /runs/{run_id} loads the saved trace from SQLite
"""

from pathlib import Path
from fastapi.testclient import TestClient

import main
from agent.harness import run_agent
from agent.store import RunStore


def make_temp_store(tmp_path: Path) -> RunStore:
    return RunStore(db_path=str(tmp_path / "test_runs.db"))


def test_successful_run_persists_steps(tmp_path: Path):
    store = make_temp_store(tmp_path)
    result = run_agent(task="Multiply and look up caching", store=store, max_steps=5)

    assert result.status == "DONE"
    assert result.steps_taken == 3  # 2 tool steps + 1 DONE step
    assert "96" in (result.final_answer or "")
    assert "Redis" in (result.final_answer or "")

    # Verify it was genuinely saved in SQLite
    loaded = store.get_run(result.run_id)
    assert loaded is not None
    assert loaded["status"] == "DONE"
    assert len(loaded["steps"]) == 3


def test_loop_detection_stops_repeated_call(tmp_path: Path):
    store = make_temp_store(tmp_path)
    result = run_agent(task="Loop demo", store=store, max_steps=5, simulate_loop=True)

    assert result.status == "FAILED"
    assert "Loop detected" in (result.error or "")
    assert result.steps_taken == 2  # 1st succeeds, 2nd identical call stops immediately


def test_invalid_tool_arguments_rejected(tmp_path: Path):
    store = make_temp_store(tmp_path)
    result = run_agent(task="Bad args demo", store=store, max_steps=5, simulate_bad_tool=True)

    assert result.status == "FAILED"
    assert "Invalid arguments" in (result.error or "")


def test_max_steps_guard(tmp_path: Path):
    store = make_temp_store(tmp_path)
    result = run_agent(task="Short limit", store=store, max_steps=1)

    assert result.status == "FAILED"
    assert "max_steps" in (result.error or "")


def test_api_endpoints_create_and_fetch_run(tmp_path: Path):
    # Point the FastAPI app at an isolated temporary DB for this test
    main.store = make_temp_store(tmp_path)
    client = TestClient(main.app)

    create_res = client.post("/runs", json={"task": "API demo", "max_steps": 5})
    assert create_res.status_code == 200
    run_id = create_res.json()["run_id"]

    fetch_res = client.get(f"/runs/{run_id}")
    assert fetch_res.status_code == 200
    assert fetch_res.json()["status"] == "DONE"
    assert fetch_res.json()["run_id"] == run_id
