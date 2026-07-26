# CLAUDE.md

Reference ai-coding-tools/rules-of-engagement.md for general rules for this repository

## What this is

A research-assistant **agent backend**: it accepts a research task, runs an agent
loop (reason → call a tool → observe → repeat), streams progress, tracks cost,
and (in later sprints) persists state and serves over SSE. The current code is a
**scaffold** — the tool-schema pattern and the raw agent loop are implemented and
validated; FastAPI, Postgres/pgvector, SSE, web tools, and tracing are not yet
wired (see "Build status" below). `flagship_agent_backend_spec.md` is the full
plan and the source of truth for scope and build order.

## Commands

```bash
# Setup (a .venv already exists from initial validation)
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

# Run one task end-to-end with the live stream printed to the terminal
export ANTHROPIC_API_KEY=...
python -m app.run_demo "Compare the licensing models of Postgres, MySQL, and SQLite."
# (no arg -> uses the default licensing-comparison task)
```

There is **no test suite, linter, or build step yet**. To smoke-test the parts
that don't need an API key (schema generation, validation, timeout/retry, cost
math), run a script against the `app.tools` / `app.agent` modules directly — the
loop and tools are plain async functions/classes with no server to boot.

## Architecture

The whole design hinges on two pieces; read them first.

**1. The tool-schema pattern — `app/tools/base.py`**
Every tool subclasses `Tool` and declares three things: `name`, `description`
(the description is a prompt — the model decides whether to call based on it),
and a Pydantic `Input` model. That `Input` model *is* the JSON schema sent to the
API (`to_schema()`) **and** the validator run on every call. Subclasses implement
only `execute(args, ctx)`; the shared `run()` method enforces all cross-cutting
behavior so individual tools stay tiny:
- validate args → return a structured `{"error", "details"}` on bad input (never throw into the loop)
- `asyncio.wait_for` timeout + exponential-backoff retry
- `ToolError` = deterministic failure (reported to the model, **not** retried); any other exception = transient (retried up to `max_retries`)
- output is a Pydantic model, JSON-serialized and char-capped

When adding a tool, subclass `Tool` — do not special-case it in the loop. Set
`parallel_safe = False` for tools that mutate shared state (e.g. `save_note`).

**2. The raw agent loop — `app/agent/loop.py`**
`run_agent()` is the hand-rolled reason→act→observe loop (intentionally not a
framework). Per iteration: stream an LLM call with the full history + tool
schemas → fold `usage` into the `CostTracker` → append the assistant turn
**verbatim** (`response.content`, so thinking-block signatures survive a
thinking+tool-use turn) → if no `tool_use` blocks, finish; otherwise execute all
requested tools concurrently via `asyncio.gather` and append results as one user
turn. A `max_iterations` cap prevents runaway loops.

**The two seams that make the loop reusable:**
- **`EventSink` callback** (`app/agent/events.py`) — the loop pushes structured
  events (`ThinkingDelta`, `TextDelta`, `ToolCallEvent`, `ToolResultEvent`,
  `UsageEvent`, `DoneEvent`) to an async callback. The loop is decoupled from
  *how* events are delivered, so the same `run_agent()` drives the CLI demo now
  and the SSE endpoint later. To add streaming over HTTP, write a sink that
  serializes each event to a `data:` frame — don't touch the loop.
- **`RunContext`** (`app/tools/base.py`) — per-run mutable state handed to every
  tool. `notes` is an in-memory stand-in for Postgres-backed run state; the db
  pool, embeddings client, and trace handle will hang off this same object.
  Keeping it explicit (not a global) keeps runs isolated and tools testable.

**Config & cost — `app/config.py`, `app/agent/cost.py`**
`AgentConfig` holds the model id, effort, max-iterations, and system prompt.
`PRICING` maps model → per-Mtok rates; `CostTracker.add(usage)` accumulates
tokens across calls and computes `total_cost_usd`. If you change the model,
add its pricing to `PRICING` or `total_cost_usd` will raise.

## Conventions specific to this codebase

- **Model:** `claude-opus-4-8` with **adaptive thinking** (`{"type": "adaptive"}`)
  and `output_config={"effort": ...}`. Do not use `budget_tokens` or sampling
  params (`temperature`/`top_p`/`top_k`) — they return 400 on this model.
- **Streaming is the default** for LLM calls (the loop uses `client.messages.stream`
  + `get_final_message`); `thinking.display="summarized"` is set so reasoning can
  be shown live.
- **Tools never raise into the loop.** A failed tool becomes an `is_error`
  `tool_result` the model can read and recover from. Preserve this — it's what
  lets the agent retry / switch tools / give up gracefully.
- `query_docs` is currently an **in-memory keyword stub** (`_STUB_CORPUS_SEARCH`
  in `app/tools/builtins.py`) so the loop runs without Postgres. The real
  pgvector query is sketched in a `TODO(day 19+)` there.

## Build status (per the spec's day plan)

Implemented: tool-schema pattern, raw agent loop, parallel tool execution,
timeout/retry/structured errors, token+cost accounting, streaming event hook,
`save_note` + `query_docs` (local).
Not yet wired (look for `TODO` markers): Postgres state persistence after each
step, real pgvector retrieval, `web_search` + `fetch_url`, FastAPI `/research`
SSE endpoint, Langfuse/LangSmith tracing, eval harness, LangGraph port.
