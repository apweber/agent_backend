"""Structured events emitted by the agent loop.

The loop pushes these to an async callback as it runs. In the scaffold the demo
just prints them; in days 25-27 the SSE endpoint serialises each one to a
`data:` frame so the client sees reasoning, tool calls, and results live.

Keeping the loop decoupled from *how* events are delivered (callback, not a
hard-coded SSE writer) is what makes the same loop reusable behind FastAPI,
in tests, and in the CLI demo.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Union


@dataclass
class ThinkingDelta:
    """A chunk of the model's (summarised) reasoning."""

    text: str
    type: str = "thinking_delta"


@dataclass
class TextDelta:
    """A chunk of the model's user-facing answer text."""

    text: str
    type: str = "text_delta"


@dataclass
class ToolCallEvent:
    """The model requested a tool call (emitted before execution)."""

    tool_use_id: str
    name: str
    input: dict[str, Any]
    iteration: int
    type: str = "tool_call"


@dataclass
class ToolResultEvent:
    """A tool finished (emitted after execution). `summary` is truncated."""

    tool_use_id: str
    name: str
    is_error: bool
    summary: str
    type: str = "tool_result"


@dataclass
class UsageEvent:
    """Running token/cost totals after each LLM call."""

    iteration: int
    cost: dict[str, Any]
    type: str = "usage"


@dataclass
class DoneEvent:
    """Terminal event: the run finished (or stopped)."""

    reason: str  # "end_turn" | "max_iterations" | "refusal"
    final_text: str
    cost: dict[str, Any]
    notes: list[dict[str, Any]] = field(default_factory=list)
    type: str = "done"


AgentEvent = Union[
    ThinkingDelta,
    TextDelta,
    ToolCallEvent,
    ToolResultEvent,
    UsageEvent,
    DoneEvent,
]
