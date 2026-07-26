"""The raw agent loop: reason -> act -> observe -> repeat.

Deliberately small and hand-rolled (no framework) so every line is legible:

    1. Append the user task to message history.
    2. Call the LLM with the history AND the tool schemas (streaming).
    3. If the model returns a final answer -> stream it, persist, done.
    4. If it returns tool calls -> execute them (in parallel), append each
       result to history, go to 2.
    5. Enforce a max-iterations cap.

What this scaffold already does that demos skip:
    - Parallel tool execution via asyncio.gather when the model asks for
      several independent calls in one turn.
    - Per-tool timeout + retry + structured errors (in Tool.run).
    - Token + cost accounting on every LLM call (CostTracker).
    - Streaming of model text, reasoning, and structured step events over a
      callback the SSE endpoint can consume directly.

Not yet wired (later sprints, marked TODO): Postgres state persistence after
each step, and Langfuse/LangSmith tracing around each LLM + tool span.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import anthropic

from app.agent.cost import CostTracker
from app.agent.events import (
    AgentEvent,
    DoneEvent,
    TextDelta,
    ThinkingDelta,
    ToolCallEvent,
    ToolResultEvent,
    UsageEvent,
)
from app.config import AgentConfig
from app.tools.base import RunContext, Tool

# A consumer for streamed events. The CLI demo prints; the SSE endpoint forwards.
EventSink = Callable[[AgentEvent], Awaitable[None]]

_SUMMARY_LEN = 280


@dataclass
class AgentResult:
    run_id: str
    final_text: str
    stop_reason: str  # "end_turn" | "max_iterations" | "refusal"
    cost: dict[str, Any]
    notes: list[dict[str, Any]]
    messages: list[dict[str, Any]]  # full transcript (to persist / inspect)


async def _noop_sink(_: AgentEvent) -> None:
    return None


async def run_agent(
    task: str,
    *,
    tools: list[Tool],
    client: anthropic.AsyncAnthropic,
    config: AgentConfig | None = None,
    on_event: EventSink | None = None,
    run_id: str | None = None,
) -> AgentResult:
    config = config or AgentConfig()
    on_event = on_event or _noop_sink
    run_id = run_id or f"run_{uuid.uuid4().hex[:12]}"

    registry: dict[str, Tool] = {t.name: t for t in tools}
    tool_schemas = [t.to_schema() for t in tools]
    ctx = RunContext(run_id=run_id)
    cost = CostTracker(model=config.model)

    messages: list[dict[str, Any]] = [{"role": "user", "content": task}]
    final_text = ""
    stop = "max_iterations"

    for iteration in range(config.max_iterations):
        # --- step 2: call the LLM with history + tools, streaming ----------
        async with client.messages.stream(
            model=config.model,
            max_tokens=config.max_tokens,
            system=config.system_prompt,
            thinking={"type": "adaptive", "display": config.thinking_display},
            output_config={"effort": config.effort},
            tools=tool_schemas,
            messages=messages,
        ) as stream:
            async for event in stream:
                if event.type == "content_block_delta":
                    if event.delta.type == "text_delta":
                        await on_event(TextDelta(text=event.delta.text))
                    elif event.delta.type == "thinking_delta":
                        await on_event(ThinkingDelta(text=event.delta.thinking))
            response = await stream.get_final_message()

        cost.add(response.usage)
        await on_event(UsageEvent(iteration=iteration, cost=cost.summary()))

        # Append the assistant turn verbatim. Passing back the full content
        # list preserves thinking blocks (with signatures) and tool_use blocks,
        # which the API requires when continuing a thinking + tool-use turn.
        messages.append({"role": "assistant", "content": response.content})

        # TODO(day 19+): persist {run_id, iteration, messages, cost} to Postgres
        # here so a crashed run is inspectable and resumable.

        if response.stop_reason == "refusal":
            stop = "refusal"
            final_text = _collect_text(response) or "(model refused to respond)"
            break

        tool_uses = [b for b in response.content if b.type == "tool_use"]
        if not tool_uses:
            # --- step 3: final answer ---------------------------------------
            stop = "end_turn"
            final_text = _collect_text(response)
            break

        # --- step 4: execute requested tools in parallel -------------------
        for block in tool_uses:
            await on_event(
                ToolCallEvent(
                    tool_use_id=block.id,
                    name=block.name,
                    input=dict(block.input),
                    iteration=iteration,
                )
            )

        results = await asyncio.gather(
            *(_dispatch(registry, block, ctx, on_event) for block in tool_uses)
        )
        # Tool results go back as a single user turn.
        messages.append({"role": "user", "content": results})

    await on_event(
        DoneEvent(
            reason=stop,
            final_text=final_text,
            cost=cost.summary(),
            notes=ctx.notes,
        )
    )
    return AgentResult(
        run_id=run_id,
        final_text=final_text,
        stop_reason=stop,
        cost=cost.summary(),
        notes=ctx.notes,
        messages=messages,
    )


async def _dispatch(
    registry: dict[str, Tool],
    block: Any,
    ctx: RunContext,
    on_event: EventSink,
) -> dict[str, Any]:
    """Run one tool_use block and shape it into a tool_result block."""
    tool = registry.get(block.name)
    if tool is None:
        # Model hallucinated a tool name — hand back a recoverable error.
        outcome_content = json.dumps({"error": f"unknown tool {block.name!r}"})
        is_error = True
    else:
        outcome = await tool.run(dict(block.input), ctx)
        outcome_content = outcome.content
        is_error = outcome.is_error

    await on_event(
        ToolResultEvent(
            tool_use_id=block.id,
            name=block.name,
            is_error=is_error,
            summary=outcome_content[:_SUMMARY_LEN],
        )
    )
    return {
        "type": "tool_result",
        "tool_use_id": block.id,
        "content": outcome_content,
        "is_error": is_error,
    }


def _collect_text(response) -> str:
    return "".join(b.text for b in response.content if b.type == "text").strip()
