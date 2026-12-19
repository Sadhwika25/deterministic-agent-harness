"""
store.py
--------
Tiny SQLite database for saving every agent run and every step.

Why persist state?
If the server crashes halfway through a multi-step agent task,
you still have the exact trace of what happened and can inspect
whether a failure was in the tool, the validation, or the planner.
"""

import json
import sqlite3
from pathlib import Path

from agent.schemas import StepRecord


class RunStore:
    def __init__(self, db_path: str = "agent_runs.db"):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        """Create tables if they do not exist yet."""
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    task TEXT NOT NULL,
                    status TEXT NOT NULL,
                    final_answer TEXT,
                    error TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS steps (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    step_number INTEGER NOT NULL,
                    state TEXT NOT NULL,
                    tool_name TEXT,
                    arguments_json TEXT,
                    observation TEXT NOT NULL,
                    error TEXT
                )
                """
            )

    def create_run(self, run_id: str, task: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO runs (run_id, task, status) VALUES (?, ?, ?)",
                (run_id, task, "RUNNING"),
            )

    def save_step(self, run_id: str, step: StepRecord) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO steps
                    (run_id, step_number, state, tool_name, arguments_json, observation, error)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    step.step_number,
                    step.state,
                    step.tool_name,
                    json.dumps(step.arguments) if step.arguments is not None else None,
                    step.observation,
                    step.error,
                ),
            )

    def finish_run(
        self,
        run_id: str,
        status: str,
        final_answer: str | None = None,
        error: str | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE runs SET status = ?, final_answer = ?, error = ? WHERE run_id = ?",
                (status, final_answer, error, run_id),
            )

    def get_run(self, run_id: str) -> dict | None:
        """Load a run and all its saved steps from SQLite."""
        with self._connect() as conn:
            run_row = conn.execute(
                "SELECT run_id, task, status, final_answer, error FROM runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            if run_row is None:
                return None

            step_rows = conn.execute(
                """
                SELECT step_number, state, tool_name, arguments_json, observation, error
                FROM steps
                WHERE run_id = ?
                ORDER BY step_number ASC
                """,
                (run_id,),
            ).fetchall()

        steps = [
            StepRecord(
                step_number=row["step_number"],
                state=row["state"],
                tool_name=row["tool_name"],
                arguments=json.loads(row["arguments_json"]) if row["arguments_json"] else None,
                observation=row["observation"],
                error=row["error"],
            )
            for row in step_rows
        ]
        return {
            "run_id": run_row["run_id"],
            "task": run_row["task"],
            "status": run_row["status"],
            "final_answer": run_row["final_answer"],
            "error": run_row["error"],
            "steps_taken": len(steps),
            "steps": steps,
        }
