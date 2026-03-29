from __future__ import annotations

import re
from typing import Any

from rag.metadata import score_metadata_match


def _query_terms(query: str) -> list[str]:
    return re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_/-]+\b", query.lower())


def basic_retrieve(query: str, embedder: Any, vector_store: Any, top_k: int = 5) -> list[dict[str, Any]]:
    query_vector = embedder.transform([query])
    return vector_store.search(query_vector, top_k=top_k)


def hybrid_retrieve(
    query: str,
    embedder: Any,
    vector_store: Any,
    metadata_map: dict[str, dict[str, Any]],
    top_k: int = 5,
) -> list[dict[str, Any]]:
    candidate_results = basic_retrieve(query, embedder, vector_store, top_k=max(top_k * 4, 10))
    query_terms = _query_terms(query)
    reranked_results: list[dict[str, Any]] = []

    for result in candidate_results:
        record = result["record"]
        metadata_record = metadata_map.get(record["source_name"], {})
        metadata_score = score_metadata_match(query, metadata_record)

        keyword_boost = 0.0
        record_text = record["text"].lower()
        for term in query_terms:
            if term in record_text:
                keyword_boost += 0.15
            if term in record.get("function_name", "").lower():
                keyword_boost += 0.35
            if term in " ".join(record.get("keywords", [])).lower():
                keyword_boost += 0.20

        reranked_results.append(
            {
                "score": result["score"] + metadata_score + keyword_boost,
                "vector_score": result["score"],
                "metadata_score": metadata_score,
                "keyword_boost": keyword_boost,
                "record": record,
            }
        )

    reranked_results.sort(key=lambda item: item["score"], reverse=True)
    return reranked_results[:top_k]
