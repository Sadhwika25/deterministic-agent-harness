"""
schemas.py
----------
Defines the strict Pydantic shapes for:
- A tool call requested by the planner (LLM)
- A single saved step in the execution trace
- The final result returned for an agent run
"""

from typing import Any, Literal
from pydantic import BaseModel, Field


class ToolCall(BaseModel):
    """A single action the agent wants to perform."""

    tool_name: str = Field(..., min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)


class StepRecord(BaseModel):
    """One checkpointed step saved to SQLite so we can inspect or resume runs."""

    step_number: int
    state: Literal["PLAN", "TOOL_CALL", "VALIDATE", "OBSERVE", "DONE", "FAILED"]
    tool_name: str | None = None
    arguments: dict[str, Any] | None = None
    observation: str
    error: str | None = None


class RunRequest(BaseModel):
    """Input for starting a new agent run via POST /runs."""

    task: str = Field(..., min_length=1, examples=["Calculate 12 * 8 and look up caching"])
    max_steps: int = Field(default=5, ge=1, le=20)
    simulate_loop: bool = Field(
        default=False,
        description="Demo flag: forces the planner to repeat the same call to trigger loop detection.",
    )
    simulate_bad_tool: bool = Field(
        default=False,
        description="Demo flag: forces an invalid tool call to show validation catching errors.",
    )


class RunResult(BaseModel):
    """Final status and full step-by-step trace of an agent run."""

    run_id: str
    task: str
    status: Literal["DONE", "FAILED"]
    final_answer: str | None = None
    error: str | None = None
    steps_taken: int
    steps: list[StepRecord]
