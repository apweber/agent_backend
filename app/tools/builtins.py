"""Starter tool set: the two fully-local tools (no external deps).

`save_note` and `query_docs` are deliberately first — they prove the loop
end-to-end without a search API or network. `web_search` / `fetch_url` come
later (days 22-24) and slot in by subclassing `Tool` the same way.
"""

from __future__ import annotations

import uuid
from typing import Literal

from pydantic import BaseModel, Field

from app.tools.base import RunContext, Tool, ToolError

# Cap output so a tool can't blow the context window (spec: bounded output).
MAX_CHUNK_CHARS = 1_000
MAX_K = 10


class SaveNote(Tool):
    name = "save_note"
    description = (
        "Save an intermediate finding to the run's notebook so you can build up "
        "and reference research as you work. Use this whenever you learn "
        "something worth keeping. Returns the saved note's id."
    )

    class Input(BaseModel):
        note: str = Field(..., min_length=1, description="The finding to record.")
        tag: str = Field(
            "general",
            description="A short category label, e.g. 'source', 'finding', 'todo'.",
        )

    class Output(BaseModel):
        ok: Literal[True] = True
        note_id: str

    # Writing to in-memory run state never blocks or fails transiently.
    parallel_safe = False  # serialise writes to the shared notes list

    async def execute(self, args: "SaveNote.Input", ctx: RunContext) -> "SaveNote.Output":
        note_id = f"note_{uuid.uuid4().hex[:8]}"
        ctx.notes.append({"id": note_id, "tag": args.tag, "note": args.note})
        return self.Output(note_id=note_id)


class QueryDocs(Tool):
    name = "query_docs"
    description = (
        "Search the indexed document corpus for passages relevant to a query. "
        "Returns up to k chunks, each with its source and a relevance score. "
        "Use this to ground answers in the local knowledge base before searching "
        "the web."
    )
    timeout_s = 5.0

    class Input(BaseModel):
        query: str = Field(..., min_length=1, description="What to search for.")
        k: int = Field(4, ge=1, le=MAX_K, description="Max number of chunks to return.")

    class Chunk(BaseModel):
        chunk: str
        source: str
        score: float

    class Output(BaseModel):
        results: list["QueryDocs.Chunk"]

    async def execute(self, args: "QueryDocs.Input", ctx: RunContext) -> "QueryDocs.Output":
        # TODO(day 19+): replace this stub with real pgvector retrieval —
        #   1. embed args.query
        #   2. SELECT chunk, source, 1 - (embedding <=> $1) AS score
        #        FROM doc_chunks ORDER BY embedding <=> $1 LIMIT $2
        #   3. truncate each chunk to MAX_CHUNK_CHARS
        # For now, return a structured empty result so the loop is exercisable.
        hits = _STUB_CORPUS_SEARCH(args.query, args.k)
        if not hits:
            # A clean, recoverable signal — the model can fall back to web_search.
            raise ToolError(f"no indexed documents matched {args.query!r}")
        return self.Output(
            results=[
                self.Chunk(
                    chunk=h["chunk"][:MAX_CHUNK_CHARS],
                    source=h["source"],
                    score=h["score"],
                )
                for h in hits
            ]
        )


# --- temporary in-memory corpus so the scaffold runs without Postgres ----------
_FAKE_DOCS = [
    {
        "source": "postgres-license.md",
        "chunk": "PostgreSQL is released under the PostgreSQL License, a permissive "
        "open-source license similar to the BSD or MIT licenses.",
    },
    {
        "source": "mysql-license.md",
        "chunk": "MySQL is dual-licensed: available under the GPLv2 for open-source "
        "use and under a commercial license from Oracle for proprietary use.",
    },
    {
        "source": "sqlite-license.md",
        "chunk": "SQLite is in the public domain. The authors disclaim copyright; "
        "no license is required to use, modify, or distribute it.",
    },
]


def _STUB_CORPUS_SEARCH(query: str, k: int) -> list[dict]:
    """Naive keyword overlap — placeholder for embedding-based retrieval."""
    q_terms = {t.lower() for t in query.split()}
    scored = []
    for doc in _FAKE_DOCS:
        text = f"{doc['source']} {doc['chunk']}".lower()
        overlap = sum(1 for t in q_terms if t in text)
        if overlap:
            scored.append({**doc, "score": round(overlap / max(len(q_terms), 1), 3)})
    scored.sort(key=lambda d: d["score"], reverse=True)
    return scored[:k]
