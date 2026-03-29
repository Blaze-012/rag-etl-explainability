from __future__ import annotations

import json
from pathlib import Path
from typing import Any


DEFAULT_OPENAI_SETTINGS = {
    "model": "gpt-4.1-mini",
    "currency": "INR",
    "starting_credit": None,
    "pricing_per_million_tokens": {
        "input": 36.85,
        "output": 147.4,
    },
}


def load_openai_settings(project_root: Path) -> dict[str, Any]:
    secrets_path = project_root / "secrets" / "openai.secrets.json"
    settings = dict(DEFAULT_OPENAI_SETTINGS)
    settings["pricing_per_million_tokens"] = dict(DEFAULT_OPENAI_SETTINGS["pricing_per_million_tokens"])
    settings["secrets_path"] = str(secrets_path)
    settings["secrets_file_found"] = secrets_path.exists()

    if secrets_path.exists():
        loaded = json.loads(secrets_path.read_text(encoding="utf-8"))
        settings.update({key: value for key, value in loaded.items() if key not in {"pricing_per_million_tokens", "pricing_usd_per_million_tokens"}})
        if "pricing_per_million_tokens" in loaded:
            settings["pricing_per_million_tokens"].update(loaded["pricing_per_million_tokens"])
        if "pricing_usd_per_million_tokens" in loaded:
            settings["pricing_per_million_tokens"].update(loaded["pricing_usd_per_million_tokens"])
        if "api_key" not in settings or not settings.get("api_key"):
            settings["api_key"] = loaded.get("OPENAI_API_KEY") or loaded.get("openai_api_key")
        if settings.get("starting_credit") is None and loaded.get("starting_credit_usd") is not None:
            settings["starting_credit"] = loaded.get("starting_credit_usd")
        if loaded.get("currency") is None and loaded.get("starting_credit_usd") is not None:
            settings["currency"] = "USD"

    return settings
