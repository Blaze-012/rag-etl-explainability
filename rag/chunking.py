from __future__ import annotations

import ast
import re
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class CodeChunk:
    chunk_id: str
    source_path: str
    source_name: str
    function_name: str
    start_line: int
    end_line: int
    text: str
    keywords: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_keywords(text: str) -> list[str]:
    candidates = re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_./-]+\b", text)
    unique_terms: list[str] = []
    for candidate in candidates:
        normalized = candidate.lower()
        if normalized not in unique_terms:
            unique_terms.append(normalized)
    return unique_terms[:40]


def _build_chunk(
    document: dict[str, Any],
    chunk_index: int,
    function_name: str,
    start_line: int,
    end_line: int,
    text: str,
) -> CodeChunk:
    return CodeChunk(
        chunk_id=f"{document['source_name']}::chunk_{chunk_index}",
        source_path=document["source_path"],
        source_name=document["source_name"],
        function_name=function_name,
        start_line=start_line,
        end_line=end_line,
        text=text.strip(),
        keywords=_extract_keywords(text),
    )


def _fixed_size_chunks(document: dict[str, Any], chunk_size: int = 80, overlap: int = 15) -> list[CodeChunk]:
    lines = document["text"].splitlines()
    chunks: list[CodeChunk] = []
    start = 0
    chunk_index = 0

    while start < len(lines):
        end = min(start + chunk_size, len(lines))
        chunk_text = "\n".join(lines[start:end]).strip()
        if chunk_text:
            chunks.append(
                _build_chunk(
                    document=document,
                    chunk_index=chunk_index,
                    function_name="module_chunk",
                    start_line=start + 1,
                    end_line=end,
                    text=chunk_text,
                )
            )
            chunk_index += 1

        if end >= len(lines):
            break
        start = max(end - overlap, start + 1)

    return chunks


def chunk_documents(documents: list[dict[str, Any]]) -> list[CodeChunk]:
    chunks: list[CodeChunk] = []

    for document in documents:
        source_text = document["text"]
        source_lines = source_text.splitlines()

        try:
            tree = ast.parse(source_text)
        except SyntaxError:
            chunks.extend(_fixed_size_chunks(document))
            continue

        function_nodes = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
        function_nodes = sorted(function_nodes, key=lambda node: node.lineno)

        chunk_index = 0
        if function_nodes:
            first_function_line = function_nodes[0].lineno
            header_text = "\n".join(source_lines[: first_function_line - 1]).strip()
            if header_text:
                chunks.append(
                    _build_chunk(
                        document=document,
                        chunk_index=chunk_index,
                        function_name="module_header",
                        start_line=1,
                        end_line=first_function_line - 1,
                        text=header_text,
                    )
                )
                chunk_index += 1

        for node in function_nodes:
            end_line = getattr(node, "end_lineno", node.lineno)
            function_text = "\n".join(source_lines[node.lineno - 1 : end_line]).strip()
            chunks.append(
                _build_chunk(
                    document=document,
                    chunk_index=chunk_index,
                    function_name=node.name,
                    start_line=node.lineno,
                    end_line=end_line,
                    text=function_text,
                )
            )
            chunk_index += 1

        if not function_nodes:
            chunks.extend(_fixed_size_chunks(document))

    return chunks

