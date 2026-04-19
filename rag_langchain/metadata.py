from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

from langchain_core.documents import Document


TARGET_COLUMNS = {
    "ticket_id",
    "created_date",
    "resolved_date",
    "status",
    "priority",
    "category",
    "source",
    "description",
}


TRANSFORMATION_PATTERNS = {
    "date_parsing": ["pd.to_datetime", "_parse_mixed_datetime"],
    "status_normalization": ["status", "_normalize_status"],
    "priority_derivation": ["priority", "_derive_priority", "_infer_priority", "_normalize_priority"],
    "category_cleaning": ["category", "_clean_text"],
    "warehouse_write": ["update_tickets", "to_csv"],
    "source_assignment": ['source"', "source'"],
}


def _function_names(code: str) -> list[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    return [node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]


def _columns_touched(code: str) -> list[str]:
    touched = sorted(column for column in TARGET_COLUMNS if re.search(rf"\b{re.escape(column)}\b", code))
    return touched


def _transformation_tags(code: str) -> list[str]:
    lowered = code.lower()
    tags: list[str] = []
    for tag, patterns in TRANSFORMATION_PATTERNS.items():
        if any(pattern.lower() in lowered for pattern in patterns):
            tags.append(tag)
    return tags


def _input_datasets(code: str) -> list[str]:
    return sorted(set(re.findall(r"real_dataset_[abc]\.csv|dataset_[ABC]", code)))


def extract_document_metadata(documents: list[Document], output_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    """Extract simple lineage metadata from each source document.

    This is intentionally rule-based so future RAG answers can show transparent
    signals such as "this notebook touches priority" or "this file writes output".
    """
    metadata_map: dict[str, dict[str, Any]] = {}
    for document in documents:
        source_name = document.metadata["source_name"]
        code = document.page_content
        metadata_map[source_name] = {
            "source_name": source_name,
            "relative_path": document.metadata.get("relative_path"),
            "document_role": document.metadata.get("document_role"),
            "functions": _function_names(code),
            "input_datasets": _input_datasets(code),
            "columns_touched": _columns_touched(code),
            "transformation_tags": _transformation_tags(code),
            "writes_final_table": "update_tickets" in code or "final_tickets.csv" in code,
        }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "metadata.json").write_text(json.dumps(metadata_map, indent=2), encoding="utf-8")

    return metadata_map


def metadata_context_for_docs(docs: list[Document], metadata_map: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    context: list[dict[str, Any]] = []
    for doc in docs:
        source_name = doc.metadata.get("source_name")
        if source_name and source_name not in seen and source_name in metadata_map:
            seen.add(source_name)
            context.append(metadata_map[source_name])
    return context

