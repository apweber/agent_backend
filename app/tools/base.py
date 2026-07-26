"""The tool-schema pattern.

Every tool follows the same shape so the agent loop can treat them uniformly:

    1. A Pydantic `Input` model — this *is* the JSON schema the LLM sees, and the
       validator we run on every call before executing. Malformed arguments are
       rejected with a structured error the model can read and recover from.
    2. An async `execute()` that does one job and returns a Pydantic model
       (bounded, typed output).
    3. A shared `run()` wrapper (defined here, not per-tool) that enforces the
       cross-cutting rules from the spec: validate -> timeout -> retry w/ backoff
       -> structured error on failure. A tool never throws into the loop.

Design rules (from the spec):
    - One job per tool. Descriptive name + description (the description is a prompt).
    - Strict typed schemas; validate every argument.
    - Bounded, predictable output (cap counts, truncate long text).
    - Every tool can fail gracefully -> {"error": "..."} instead of an exception.
"""

from __future__ import annotations

import abc
import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, ClassVar

from pydantic import BaseModel, ValidationError


class ToolError(Exception):
    """Raised by a tool for a clean, *deterministic* failure.

    Use this for "I tried and it won't work" (bad URL, no results, blocked) —
    the loop turns it into a structured tool_result and lets the model decide
    what to do next. It is NOT retried, because retrying won't change the
    outcome. For transient failures (timeouts, 5xx), raise the underlying
    exception instead and let `Tool.run` retry with backoff.
    """


@dataclass
class RunContext:
    """Per-run mutable state handed to every tool.

    This is the seam where state persistence lands later: `notes` is an
    in-memory stand-in for a Postgres-backed run-state / steps table, and a db
    handle / pgvector pool will hang off here too. Keeping it explicit (rather
    than a global) keeps tools testable and runs isolated.
    """

    run_id: str
    notes: list[dict[str, Any]] = field(default_factory=list)
    # Later: db pool, embeddings client, http client, langfuse trace handle...


@dataclass
class ToolOutcome:
    """Normalised result of a tool call, ready to become a tool_result block."""

    content: str  # JSON string sent back to the model
    is_error: bool = False

    @classmethod
    def ok(cls, payload: BaseModel | dict[str, Any]) -> "ToolOutcome":
        if isinstance(payload, BaseModel):
            return cls(content=payload.model_dump_json(), is_error=False)
        return cls(content=json.dumps(payload, default=str), is_error=False)

    @classmethod
    def error(cls, message: str, **extra: Any) -> "ToolOutcome":
        return cls(content=json.dumps({"error": message, **extra}), is_error=True)


class Tool(abc.ABC):
    """Base class for all tools.

    Subclasses set `name`, `description`, and `Input`, then implement
    `execute`. Everything else (schema generation, validation, timeout, retry,
    error shaping) is handled here so it stays consistent across tools.
    """

    name: ClassVar[str]
    description: ClassVar[str]
    Input: ClassVar[type[BaseModel]]

    # Resilience knobs — override per tool as needed.
    timeout_s: ClassVar[float] = 10.0
    max_retries: ClassVar[int] = 2  # total attempts = max_retries + 1
    base_backoff_s: ClassVar[float] = 0.5
    # Hint for the loop's scheduler: read-only tools are safe to fan out.
    parallel_safe: ClassVar[bool] = True

    def to_schema(self) -> dict[str, Any]:
        """The tool definition handed to the Messages API `tools` list."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.Input.model_json_schema(),
        }

    @abc.abstractmethod
    async def execute(self, args: BaseModel, ctx: RunContext) -> BaseModel | dict[str, Any]:
        """Do the one job. `args` is already validated against `Input`.

        Return a Pydantic model (preferred — keeps output typed and bounded) or
        a plain dict. Raise `ToolError` for a clean failure, or any other
        exception for a transient one (which will be retried).
        """
        raise NotImplementedError

    async def run(self, raw_input: dict[str, Any], ctx: RunContext) -> ToolOutcome:
        """Validate -> execute with timeout + retry -> structured outcome.

        This is what the agent loop calls. It never raises.
        """
        try:
            args = self.Input.model_validate(raw_input)
        except ValidationError as exc:
            # Hand the model a compact, actionable description of what was wrong.
            return ToolOutcome.error(
                f"invalid arguments for {self.name}",
                details=exc.errors(include_url=False, include_context=False),
            )

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                result = await asyncio.wait_for(
                    self.execute(args, ctx), timeout=self.timeout_s
                )
                return ToolOutcome.ok(result)
            except ToolError as exc:
                # Deterministic failure — don't retry, just report it.
                return ToolOutcome.error(str(exc))
            except asyncio.TimeoutError:
                last_exc = TimeoutError(f"timeout after {self.timeout_s}s")
            except Exception as exc:  # noqa: BLE001 - transient; retry then surface
                last_exc = exc

            if attempt < self.max_retries:
                await asyncio.sleep(self.base_backoff_s * (2**attempt))

        return ToolOutcome.error(
            f"{self.name} failed after {self.max_retries + 1} attempts: {last_exc}"
        )
