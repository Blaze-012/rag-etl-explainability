from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

from rag_langchain.config import LangChainRAGConfig


class OpenAIUsageCallback(BaseCallbackHandler):
    """Collect token usage from LangChain chat model responses."""

    def __init__(self) -> None:
        self.input_tokens = 0
        self.output_tokens = 0
        self.total_tokens = 0

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        for generation_list in response.generations:
            for generation in generation_list:
                message = getattr(generation, "message", None)
                usage = getattr(message, "usage_metadata", None) if message is not None else None
                if not usage:
                    continue
                self.input_tokens += int(usage.get("input_tokens", 0) or 0)
                self.output_tokens += int(usage.get("output_tokens", 0) or 0)
                self.total_tokens += int(usage.get("total_tokens", 0) or 0)


def build_usage_summary(callback: OpenAIUsageCallback, config: LangChainRAGConfig) -> dict[str, Any]:
    pricing = config.pricing_per_million_tokens
    input_rate = float(pricing.get("input", 0.0) or 0.0)
    output_rate = float(pricing.get("output", 0.0) or 0.0)
    estimated_cost = ((callback.input_tokens / 1_000_000) * input_rate) + (
        (callback.output_tokens / 1_000_000) * output_rate
    )

    return {
        "provider": "openai" if callback.total_tokens else "fallback",
        "model": config.chat_model if callback.total_tokens else None,
        "currency": config.currency,
        "input_tokens": callback.input_tokens,
        "output_tokens": callback.output_tokens,
        "total_tokens": callback.total_tokens,
        "estimated_cost": round(estimated_cost, 6),
        "starting_credit": config.starting_credit,
        "estimated_remaining_credit": config.starting_credit,
        "balance_note": "Estimated locally from configured token pricing and starting_credit.",
    }


def record_usage(summary: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    usage_log_path = output_dir / "openai_usage_log.json"

    if usage_log_path.exists():
        usage_log = json.loads(usage_log_path.read_text(encoding="utf-8"))
    else:
        usage_log = {"runs": []}

    entry = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), **summary}
    usage_log["runs"].append(entry)

    cumulative_spend = sum(float(run.get("estimated_cost", 0.0) or 0.0) for run in usage_log["runs"])
    entry["cumulative_estimated_cost"] = round(cumulative_spend, 6)
    if entry.get("starting_credit") is not None:
        entry["estimated_remaining_credit"] = round(float(entry["starting_credit"]) - cumulative_spend, 6)

    usage_log_path.write_text(json.dumps(usage_log, indent=2), encoding="utf-8")
    return entry

