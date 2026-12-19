"""
harness.py
----------
The core deterministic agent execution loop (no heavy frameworks!).

For each step up to `max_steps`:
1. PLAN      -> Decide the next ToolCall (or finish if done)
2. LOOP CHECK-> Stop immediately if the exact same tool call repeats
3. VALIDATE  -> Check that the tool exists and arguments match Pydantic schema
4. TOOL_CALL -> Execute the safe Python tool function
5. OBSERVE   -> Save the result to SQLite and pass it to the next step
"""

import json
import uuid
from pydantic import ValidationError

from agent.schemas import RunResult, StepRecord, ToolCall
from agent.store import RunStore
from agent.tools import TOOL_REGISTRY


def mock_planner(
    task: str,
    observations: list[str],
    simulate_loop: bool = False,
    simulate_bad_tool: bool = False,
) -> ToolCall | None:
    """
    A simple deterministic planner simulating what an LLM tool-caller does.
    Returns:
    - A ToolCall when more work is needed
    - None when the agent has enough info to finish

    (In production, replace this function with an LLM API call that returns ToolCall JSON.)
    """
    if simulate_bad_tool:
        return ToolCall(tool_name="multiply", arguments={"a": "not_a_number", "b": 5})

    if simulate_loop:
        # Deliberately repeats the exact same call forever -> caught by loop detector
        return ToolCall(tool_name="lookup_doc", arguments={"topic": "caching"})

    step_index = len(observations)
    if step_index == 0:
        return ToolCall(tool_name="multiply", arguments={"a": 12, "b": 8})
    if step_index == 1:
        return ToolCall(tool_name="lookup_doc", arguments={"topic": "caching"})
    return None  # All done!


def run_agent(
    task: str,
    store: RunStore,
    max_steps: int = 5,
    simulate_loop: bool = False,
    simulate_bad_tool: bool = False,
) -> RunResult:
    """Runs the agent loop deterministically and persists every step to SQLite."""
    run_id = str(uuid.uuid4())[:8]
    store.create_run(run_id, task)

    steps: list[StepRecord] = []
    observations: list[str] = []
    seen_calls: set[str] = set()  # Used for loop detection

    for step_num in range(1, max_steps + 1):
        # 1. PLAN next action
        call = mock_planner(
            task=task,
            observations=observations,
            simulate_loop=simulate_loop,
            simulate_bad_tool=simulate_bad_tool,
        )

        if call is None:
            # Planner says task is complete
            final_answer = " | ".join(observations)
            done_step = StepRecord(
                step_number=step_num,
                state="DONE",
                observation=final_answer,
            )
            store.save_step(run_id, done_step)
            steps.append(done_step)
            store.finish_run(run_id, status="DONE", final_answer=final_answer)
            return RunResult(
                run_id=run_id,
                task=task,
                status="DONE",
                final_answer=final_answer,
                steps_taken=len(steps),
                steps=steps,
            )

        # 2. LOOP DETECTION: stop if the exact same tool + arguments are repeated
        call_signature = f"{call.tool_name}:{json.dumps(call.arguments, sort_keys=True)}"
        if call_signature in seen_calls:
            err = f"Loop detected: repeated tool call '{call.tool_name}' with identical arguments."
            fail_step = StepRecord(
                step_number=step_num,
                state="FAILED",
                tool_name=call.tool_name,
                arguments=call.arguments,
                observation="Stopped execution to prevent an infinite loop.",
                error=err,
            )
            store.save_step(run_id, fail_step)
            steps.append(fail_step)
            store.finish_run(run_id, status="FAILED", error=err)
            return RunResult(
                run_id=run_id,
                task=task,
                status="FAILED",
                error=err,
                steps_taken=len(steps),
                steps=steps,
            )
        seen_calls.add(call_signature)

        # 3. VALIDATE tool exists and arguments match Pydantic schema
        if call.tool_name not in TOOL_REGISTRY:
            err = f"Unknown tool '{call.tool_name}'."
            fail_step = StepRecord(
                step_number=step_num,
                state="FAILED",
                tool_name=call.tool_name,
                arguments=call.arguments,
                observation="Rejected unknown tool before execution.",
                error=err,
            )
            store.save_step(run_id, fail_step)
            steps.append(fail_step)
            store.finish_run(run_id, status="FAILED", error=err)
            return RunResult(
                run_id=run_id,
                task=task,
                status="FAILED",
                error=err,
                steps_taken=len(steps),
                steps=steps,
            )

        schema_cls, tool_fn = TOOL_REGISTRY[call.tool_name]
        try:
            validated_args = schema_cls.model_validate(call.arguments)
        except ValidationError as exc:
            err = f"Invalid arguments for '{call.tool_name}': {exc.errors()[0]['msg']}"
            fail_step = StepRecord(
                step_number=step_num,
                state="FAILED",
                tool_name=call.tool_name,
                arguments=call.arguments,
                observation="Schema validation stopped bad tool input.",
                error=err,
            )
            store.save_step(run_id, fail_step)
            steps.append(fail_step)
            store.finish_run(run_id, status="FAILED", error=err)
            return RunResult(
                run_id=run_id,
                task=task,
                status="FAILED",
                error=err,
                steps_taken=len(steps),
                steps=steps,
            )

        # 4. TOOL_CALL + 5. OBSERVE
        obs = tool_fn(validated_args)
        observations.append(obs)
        step = StepRecord(
            step_number=step_num,
            state="OBSERVE",
            tool_name=call.tool_name,
            arguments=call.arguments,
            observation=obs,
        )
        store.save_step(run_id, step)
        steps.append(step)

    # If we reach here, the agent used up all allowed steps without finishing
    err = f"Exceeded max_steps limit ({max_steps})."
    store.finish_run(run_id, status="FAILED", error=err)
    return RunResult(
        run_id=run_id,
        task=task,
        status="FAILED",
        error=err,
        steps_taken=len(steps),
        steps=steps,
    )
