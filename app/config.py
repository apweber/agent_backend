"""Runtime configuration and model pricing.

Kept in one place so the agent loop, cost tracker, and (later) the FastAPI
settings all agree on the model id and the price-per-token used for accounting.
"""

from __future__ import annotations

from dataclasses import dataclass, field


# Prices are USD per 1,000,000 tokens. Source: Claude API pricing for
# claude-opus-4-8 (input $5 / output $25). Cache reads bill at ~0.1x input,
# cache writes at ~1.25x input. Update here if you switch models.
@dataclass(frozen=True)
class ModelPricing:
    input_per_mtok: float
    output_per_mtok: float
    cache_read_per_mtok: float
    cache_write_per_mtok: float


PRICING: dict[str, ModelPricing] = {
    "claude-opus-4-8": ModelPricing(
        input_per_mtok=5.00,
        output_per_mtok=25.00,
        cache_read_per_mtok=0.50,
        cache_write_per_mtok=6.25,
    ),
    "claude-sonnet-4-6": ModelPricing(
        input_per_mtok=3.00,
        output_per_mtok=15.00,
        cache_read_per_mtok=0.30,
        cache_write_per_mtok=3.75,
    ),
}


DEFAULT_SYSTEM_PROMPT = """\
You are a research assistant. Given a task, plan an approach, then use the \
available tools to gather evidence before answering.

Guidelines:
- Prefer calling tools over guessing. Cite sources for factual claims.
- You may request several independent tool calls in one turn; they run in parallel.
- Tools can fail and return a structured {"error": ...} result. Read the error \
and recover: retry, try a different tool, or proceed with what you have.
- Save useful intermediate findings with save_note as you go.
- When you have enough to answer, write a final, structured answer with citations \
and stop calling tools."""


@dataclass
class AgentConfig:
    model: str = "claude-opus-4-8"
    max_tokens: int = 16_000
    # Adaptive thinking depth / overall token spend: low | medium | high | max.
    effort: str = "high"
    # Hard cap on reason->act->observe cycles so a confused agent can't loop forever.
    max_iterations: int = 12
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    # Stream the model's reasoning summary so the client can show it live.
    thinking_display: str = "summarized"

    def pricing(self) -> ModelPricing:
        try:
            return PRICING[self.model]
        except KeyError as exc:  # pragma: no cover - guards a config typo
            raise ValueError(
                f"No pricing configured for model {self.model!r}; "
                f"add it to app.config.PRICING."
            ) from exc
