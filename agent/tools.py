"""
tools.py
--------
A tiny registry of safe, validated tools that the agent can call.

Why validate tool arguments with Pydantic?
Because an LLM might send wrong types (e.g., text instead of a number)
or invent arguments that don't exist. Validation catches that BEFORE
running any real function.
"""

from pydantic import BaseModel, Field


# --- 1. Argument Schemas (strict input contracts) ---

class MultiplyInput(BaseModel):
    a: float
    b: float


class LookupDocInput(BaseModel):
    topic: str = Field(..., min_length=1)


# --- 2. Tool Implementations ---

def multiply(args: MultiplyInput) -> str:
    """Safely multiplies two numbers."""
    result = args.a * args.b
    return f"{args.a} * {args.b} = {result}"


# Tiny local knowledge base (no external DB needed for learning/demo)
DOCS = {
    "caching": "Caching stores frequent results in fast memory (like Redis) to reduce latency and API cost.",
    "rate_limiting": "Rate limiting caps requests per user/window (returning HTTP 429) to prevent abuse.",
    "fallback": "Fallback switches to a backup provider when the primary provider times out or fails.",
}


def lookup_doc(args: LookupDocInput) -> str:
    """Looks up a short engineering definition."""
    key = args.topic.strip().lower()
    if key in DOCS:
        return DOCS[key]
    return f"No document found for topic '{args.topic}'. Available: {', '.join(DOCS.keys())}."


# --- 3. Tool Registry (name -> (input_schema, function)) ---

TOOL_REGISTRY: dict[str, tuple[type[BaseModel], object]] = {
    "multiply": (MultiplyInput, multiply),
    "lookup_doc": (LookupDocInput, lookup_doc),
}
