from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class LangChainRAGConfig:
    project_root: Path
    output_dir: Path
    api_key: str | None
    chat_model: str
    embedding_model: str
    currency: str
    starting_credit: float | None
    pricing_per_million_tokens: dict[str, float]
    secrets_path: Path
    secrets_file_found: bool
    chunk_size: int = 1200
    chunk_overlap: int = 180


def load_config(project_root: str | Path | None = None) -> LangChainRAGConfig:
    root = Path(project_root or Path(__file__).resolve().parents[1])
    secrets_path = root / "secrets" / "openai.secrets.json"

    settings: dict[str, Any] = {
        "api_key": None,
        "model": "gpt-4.1-mini",
        "embedding_model": "text-embedding-3-small",
        "currency": "INR",
        "starting_credit": None,
        "pricing_per_million_tokens": {
            "input": 36.85,
            "output": 147.4,
        },
    }

    if secrets_path.exists():
        loaded = json.loads(secrets_path.read_text(encoding="utf-8"))
        settings.update({key: value for key, value in loaded.items() if key != "pricing_per_million_tokens"})
        if "pricing_per_million_tokens" in loaded:
            settings["pricing_per_million_tokens"].update(loaded["pricing_per_million_tokens"])
        if not settings.get("api_key"):
            settings["api_key"] = loaded.get("OPENAI_API_KEY") or loaded.get("openai_api_key")

    return LangChainRAGConfig(
        project_root=root,
        output_dir=root / "output" / "rag_langchain",
        api_key=settings.get("api_key"),
        chat_model=settings.get("model", "gpt-4.1-mini"),
        embedding_model=settings.get("embedding_model", "text-embedding-3-small"),
        currency=settings.get("currency", "INR"),
        starting_credit=settings.get("starting_credit"),
        pricing_per_million_tokens=settings.get("pricing_per_million_tokens", {}),
        secrets_path=secrets_path,
        secrets_file_found=secrets_path.exists(),
    )

