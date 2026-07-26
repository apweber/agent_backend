"""Token + cost accounting, accumulated per run.

Every LLM call's `usage` is folded in here; the totals get logged per step and
returned with the final result. This is the data the README "trace" and the
per-run cost figure come from.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.config import PRICING


@dataclass
class CostTracker:
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    llm_calls: int = 0

    def add(self, usage) -> None:
        """Fold one response's `usage` object into the running totals.

        Accepts the SDK usage object (attribute access) and tolerates missing
        cache fields, which are `None` when caching isn't engaged.
        """
        self.llm_calls += 1
        self.input_tokens += usage.input_tokens or 0
        self.output_tokens += usage.output_tokens or 0
        self.cache_read_tokens += getattr(usage, "cache_read_input_tokens", 0) or 0
        self.cache_write_tokens += getattr(usage, "cache_creation_input_tokens", 0) or 0

    @property
    def total_cost_usd(self) -> float:
        p = PRICING[self.model]
        return (
            self.input_tokens * p.input_per_mtok
            + self.output_tokens * p.output_per_mtok
            + self.cache_read_tokens * p.cache_read_per_mtok
            + self.cache_write_tokens * p.cache_write_per_mtok
        ) / 1_000_000

    def summary(self) -> dict:
        return {
            "model": self.model,
            "llm_calls": self.llm_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "total_cost_usd": round(self.total_cost_usd, 6),
        }
