from __future__ import annotations

from typing import Any


def build_prompt(
    question: str,
    retrieved_results: list[dict[str, Any]],
    metadata_context: list[dict[str, Any]],
) -> str:
    context_blocks: list[str] = []

    for index, result in enumerate(retrieved_results, start=1):
        record = result["record"]
        context_blocks.append(
            "\n".join(
                [
                    f"[Chunk {index}]",
                    f"Source file: {record['source_name']}",
                    f"Function: {record.get('function_name', 'unknown')}",
                    f"Lines: {record.get('start_line')} - {record.get('end_line')}",
                    record["text"],
                ]
            )
        )

    metadata_blocks: list[str] = []
    for item in metadata_context:
        metadata_blocks.append(
            "\n".join(
                [
                    f"Metadata source: {item['source_name']}",
                    f"Inputs: {item.get('input_datasets', [])}",
                    f"Outputs: {item.get('output_targets', [])}",
                    f"Columns touched: {item.get('columns_touched', [])}",
                    f"Functions: {item.get('function_names', [])}",
                ]
            )
        )

    return "\n\n".join(
        [
            "You are an ETL lineage assistant.",
            "Answer only from the provided context and metadata.",
            "Do not hallucinate or infer behavior that is not supported by the retrieved evidence.",
            "Explain transformations step by step and cite source files in the answer.",
            f"Question: {question}",
            "Retrieved code context:",
            "\n\n".join(context_blocks),
            "Metadata context:",
            "\n\n".join(metadata_blocks) if metadata_blocks else "No metadata context available.",
        ]
    )
