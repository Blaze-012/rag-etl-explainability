from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _coerce_usage_value(usage: Any, name: str) -> int:
    if usage is None:
        return 0
    if isinstance(usage, dict):
        return int(usage.get(name, 0) or 0)
    return int(getattr(usage, name, 0) or 0)


def build_usage_summary(response: Any, settings: dict[str, Any]) -> dict[str, Any]:
    # LangChain returns usage_metadata as a plain dict on AIMessage, while the
    # direct OpenAI client returns nested usage objects. Support both so the
    # terminal usage report stays accurate across providers.
    usage = response
    if hasattr(response, "usage_metadata"):
        usage = getattr(response, "usage_metadata", None)
    elif hasattr(response, "usage"):
        usage = getattr(response, "usage", None)
    elif isinstance(response, dict) and "token_usage" in response:
        usage = response.get("token_usage")

    input_tokens = _coerce_usage_value(usage, "input_tokens")
    output_tokens = _coerce_usage_value(usage, "output_tokens")
    total_tokens = _coerce_usage_value(usage, "total_tokens") or (input_tokens + output_tokens)

    pricing = settings.get("pricing_per_million_tokens", {})
    input_rate = float(pricing.get("input", 0.0) or 0.0)
    output_rate = float(pricing.get("output", 0.0) or 0.0)
    estimated_cost = ((input_tokens / 1_000_000) * input_rate) + ((output_tokens / 1_000_000) * output_rate)
    currency = settings.get("currency", "USD")

    return {
        "provider": "openai",
        "model": settings.get("model"),
        "currency": currency,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "estimated_cost": round(estimated_cost, 6),
        "starting_credit": settings.get("starting_credit"),
        "estimated_remaining_credit": None,
        "balance_note": "Estimated remaining credit is derived from the local starting_credit value because the public API docs do not document a direct account balance endpoint.",
    }


def record_usage(summary: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    usage_log_path = output_dir / "openai_usage_log.json"

    if usage_log_path.exists():
        usage_log = json.loads(usage_log_path.read_text(encoding="utf-8"))
    else:
        usage_log = {"runs": []}

    entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        **summary,
    }
    usage_log["runs"].append(entry)

    cumulative_spend = sum(float(run.get("estimated_cost", 0.0) or 0.0) for run in usage_log["runs"])
    entry["cumulative_estimated_cost"] = round(cumulative_spend, 6)

    starting_credit = entry.get("starting_credit")
    if starting_credit is not None:
        entry["estimated_remaining_credit"] = round(float(starting_credit) - cumulative_spend, 6)

    usage_log_path.write_text(json.dumps(usage_log, indent=2), encoding="utf-8")
    return entry


def fallback_usage_summary(settings: dict[str, Any]) -> dict[str, Any]:
    return {
        "provider": "fallback",
        "model": None,
        "currency": settings.get("currency", "USD"),
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "estimated_cost": 0.0,
        "starting_credit": settings.get("starting_credit"),
        "estimated_remaining_credit": settings.get("starting_credit"),
        "balance_note": "No OpenAI API call was made during this run, so no API credits were used.",
    }
