from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any


TRANSFORMATION_HINTS = [
    "rename",
    "to_datetime",
    "fillna",
    "derive",
    "normalize",
    "concat",
    "update_tickets",
    "map(",
    "merge",
    "priority",
    "status",
    "category",
]


def _extract_function_names(text: str) -> list[str]:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []

    return [node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]


def _extract_columns(text: str) -> list[str]:
    columns = re.findall(r'df\["([^"]+)"\]', text)
    unique_columns: list[str] = []
    for column in columns:
        if column not in unique_columns:
            unique_columns.append(column)
    return unique_columns


def _extract_input_datasets(text: str) -> list[str]:
    return sorted(set(re.findall(r"real_dataset_[a-zA-Z0-9_]+\.csv", text)))


def _extract_output_targets(text: str) -> list[str]:
    targets = re.findall(r'table_name="([^"]+)"', text)
    if "update_tickets" in text:
        targets.append("final_tickets.csv")
    return sorted(set(targets))


def _extract_transformations(text: str) -> list[str]:
    matched_lines: list[str] = []
    for line in text.splitlines():
        lowered = line.lower()
        if any(hint in lowered for hint in TRANSFORMATION_HINTS):
            cleaned = line.strip()
            if cleaned and cleaned not in matched_lines:
                matched_lines.append(cleaned)
    return matched_lines[:20]


def extract_metadata(documents: list[dict[str, Any]], output_dir: Path) -> dict[str, dict[str, Any]]:
    metadata: dict[str, dict[str, Any]] = {}

    for document in documents:
        text = document["text"]
        source_name = document["source_name"]
        metadata[source_name] = {
            "source_name": source_name,
            "source_path": document["source_path"],
            "input_datasets": _extract_input_datasets(text),
            "output_targets": _extract_output_targets(text),
            "columns_touched": _extract_columns(text),
            "function_names": _extract_function_names(text),
            "transformations": _extract_transformations(text),
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def score_metadata_match(query: str, metadata_record: dict[str, Any]) -> float:
    query_text = query.lower()
    score = 0.0

    for file_name in [metadata_record.get("source_name", ""), metadata_record.get("source_path", "")]:
        if file_name and file_name.lower() in query_text:
            score += 4.0

    for group_name in ["columns_touched", "function_names", "transformations", "input_datasets", "output_targets"]:
        for value in metadata_record.get(group_name, []):
            lowered_value = str(value).lower()
            if lowered_value in query_text:
                score += 3.0
            elif any(token in lowered_value for token in query_text.split()):
                score += 0.25

    return score
