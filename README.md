# Research-assistant agent backend

A FastAPI service (in progress) that accepts a research task, runs a hand-rolled
agent loop (reason → call a tool → observe → repeat), streams progress back to
the client, tracks token cost, and — in later sprints — persists state and is
fully observable. The engineering *around* the agent (async tool execution,
retries, structured errors, cost accounting, streaming, state) is the point, not
the agent itself.

See [`flagship_agent_backend_spec.md`](./flagship_agent_backend_spec.md) for the
full plan and build order, and [`CLAUDE.md`](./CLAUDE.md) for an architecture
orientation.

## Quick start

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

export ANTHROPIC_API_KEY=...
python -m app.run_demo "Compare the licensing models of Postgres, MySQL, and SQLite."
```

The demo prints the live stream — reasoning (dim), tool calls / results (cyan),
per-step cost (yellow) — then the final answer.

## Layout

```
app/
├── config.py        AgentConfig + per-model pricing + system prompt
├── run_demo.py      CLI: run one task, print the live stream
├── tools/
│   ├── base.py      ★ the tool-schema pattern (Tool base class)
│   └── builtins.py  save_note + query_docs (local-only starters)
└── agent/
    ├── loop.py      ★ the raw reason→act→observe loop
    ├── cost.py      token/cost accounting per run
    └── events.py    structured stream events (the SSE seam)
```

## Design notes & decisions

These are the choices made while scaffolding — recorded so they aren't
re-litigated later.

### Tool-schema pattern
- **One `Tool` base class; subclasses only implement `execute()`.** A subclass
  declares `name`, `description`, and a Pydantic `Input` model. That model *is*
  the JSON schema sent to the API and the validator run on every call — schema
  and validation can't drift because they're the same object.
- **All cross-cutting resilience lives in `Tool.run()`, not per tool:** argument
  validation → timeout (`asyncio.wait_for`) → retry with exponential backoff →
  structured error. Adding a tool means writing `execute()` and nothing else.
- **Two failure modes, on purpose.** `ToolError` = a clean, deterministic
  failure (bad URL, no results) → reported to the model, **not retried** because
  retrying won't help. Any other exception = transient (timeout, 5xx) → retried.
- **Tools never raise into the loop.** Failures come back as an `is_error`
  `tool_result` the model reads and recovers from (retry / switch tool / give
  up). This is the behavior that separates a reliable agent from a flaky one.
- **Bounded output** — typed Pydantic results, capped result counts and chunk
  length, so one tool can't blow the context window.

### Agent loop
- **Hand-rolled, no framework** (LangGraph port comes later) so every line is
  legible. ~150 lines including docstrings.
- **Parallel tool execution** via `asyncio.gather` over all `tool_use` blocks the
  model requests in a single turn.
- **The assistant turn is appended verbatim** (`response.content`, not just the
  text). This preserves thinking blocks with their signatures, which the API
  requires when continuing a thinking + tool-use turn.
- **Token + cost accounting on every LLM call**, accumulated per run and emitted
  as a step event.
- **`max_iterations` cap** so a confused agent can't loop forever.

### Two seams that keep the loop reusable
- **Events go through an `EventSink` callback, not a hard-coded SSE writer.** The
  same `run_agent()` drives the CLI demo today and will drive the SSE endpoint
  unchanged — the SSE handler is just a sink that serializes each event to a
  `data:` frame.
- **`RunContext` is the state seam.** Today it holds an in-memory `notes` list;
  the Postgres pool, embeddings client, and trace handle attach to the same
  object. It's passed explicitly (not a global) so runs stay isolated.

### Model / API
- **`claude-opus-4-8` with adaptive thinking + `effort`.** `budget_tokens` and
  sampling params (`temperature`/`top_p`/`top_k`) are **not used** — they return
  400 on this model. Pricing for cost accounting lives in `app/config.PRICING`.
- **Streaming is the default** for LLM calls, with `thinking.display="summarized"`
  so reasoning can be shown live.

## Validated this session

Without an API call (compile + the documented SDK shapes): all modules compile,
JSON-schema generation, argument validation → structured errors, `ToolError`
recoverability (no retry), timeout+retry (verified 3 attempts), `save_note` state
mutation, and cost math ($0.10 for 10k in + 2k out at $5/$25 per Mtok).

**Not yet exercised against the live API** — the streaming-event extraction in
the loop is validated against the documented SDK event shape, not a real
response. The first run with a key is the thing to watch.

## Not yet built (see `TODO` markers and the spec)

Postgres state persistence after each step · real pgvector retrieval for
`query_docs` · `web_search` + `fetch_url` · FastAPI `/research` SSE endpoint ·
Langfuse/LangSmith tracing · eval harness · LangGraph port.
