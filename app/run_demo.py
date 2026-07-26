"""CLI demo: run one research task end-to-end and print the live stream.

    export ANTHROPIC_API_KEY=...
    python -m app.run_demo "Compare the licensing models of Postgres, MySQL, and SQLite."

This is the days 16-21 milestone in one file: it exercises the tool-schema
pattern and the raw loop, prints reasoning / tool calls / results as they
happen, and shows the per-run cost total at the end. The same `run_agent` call
is what the SSE endpoint will wrap later.
"""

from __future__ import annotations

import asyncio
import sys

import anthropic

from app.agent.events import (
    AgentEvent,
    DoneEvent,
    TextDelta,
    ThinkingDelta,
    ToolCallEvent,
    ToolResultEvent,
    UsageEvent,
)
from app.agent.loop import run_agent
from app.tools import QueryDocs, SaveNote

DEFAULT_TASK = (
    "Compare the licensing models of Postgres, MySQL, and SQLite and "
    "summarize the practical differences. Cite your sources."
)


async def _print_event(event: AgentEvent) -> None:
    """Render the stream to the terminal. Mirrors what an SSE client would do."""
    if isinstance(event, ThinkingDelta):
        print(f"\033[2m{event.text}\033[0m", end="", flush=True)
    elif isinstance(event, TextDelta):
        print(event.text, end="", flush=True)
    elif isinstance(event, ToolCallEvent):
        print(f"\n\033[36m→ {event.name}({event.input})\033[0m", flush=True)
    elif isinstance(event, ToolResultEvent):
        marker = "✗" if event.is_error else "✓"
        print(f"\033[36m  {marker} {event.summary}\033[0m", flush=True)
    elif isinstance(event, UsageEvent):
        c = event.cost
        print(
            f"\n\033[33m[step {event.iteration}] "
            f"{c['input_tokens']}in/{c['output_tokens']}out tok, "
            f"${c['total_cost_usd']:.4f} so far]\033[0m",
            flush=True,
        )
    elif isinstance(event, DoneEvent):
        print(f"\n\n\033[32m=== done ({event.reason}) ===\033[0m")
        print(f"cost: {event.cost}")
        print(f"notes saved: {len(event.notes)}")


async def main() -> None:
    task = " ".join(sys.argv[1:]) or DEFAULT_TASK
    client = anthropic.AsyncAnthropic()  # reads ANTHROPIC_API_KEY
    tools = [QueryDocs(), SaveNote()]

    print(f"\033[1mtask:\033[0m {task}\n")
    result = await run_agent(task, tools=tools, client=client, on_event=_print_event)

    print("\n\033[1mfinal answer:\033[0m")
    print(result.final_text)


if __name__ == "__main__":
    asyncio.run(main())
