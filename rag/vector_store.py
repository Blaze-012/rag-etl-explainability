from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_core.documents import Document


try:
    from langchain_community.vectorstores import FAISS
    LANGCHAIN_FAISS_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - optional dependency
    FAISS = None
    LANGCHAIN_FAISS_IMPORT_ERROR = exc


class VectorStore:
    def __init__(self) -> None:
        self.backend = "langchain-faiss" if FAISS is not None else "unavailable"
        self.index = None
        self.records: list[dict[str, Any]] = []

    def build(self, records: list[dict[str, Any]], embedder: Any) -> None:
        if FAISS is None:
            raise ImportError(f"LangChain FAISS is unavailable: {LANGCHAIN_FAISS_IMPORT_ERROR}")

        self.records = records
        documents = [
            Document(
                page_content=record["text"],
                metadata={key: value for key, value in record.items() if key != "text"},
            )
            for record in records
        ]
        self.index = FAISS.from_documents(documents, embedder.embedding_model)

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        if self.index is None:
            raise RuntimeError("Vector store has not been built yet.")

        results = self.index.similarity_search_with_score(query, k=top_k)
        return [
            {
                "score": 1.0 / (1.0 + max(float(score), 0.0)),
                "record": {
                    **document.metadata,
                    "text": document.page_content,
                },
            }
            for document, score in results
        ]

    def save_manifest(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "backend": self.backend,
            "record_count": len(self.records),
            "records": self.records,
        }
        (output_dir / "vector_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
