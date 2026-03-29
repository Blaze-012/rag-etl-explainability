from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from rag.chunking import CodeChunk, chunk_documents
from rag.embeddings import create_embedder
from rag.ingest import load_documents
from rag.metadata import extract_metadata
from rag.prompt import build_prompt
from rag.retrieval import basic_retrieve, hybrid_retrieve
from rag.vector_store import VectorStore


try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - optional dependency
    OpenAI = None


class ETLRAGSystem:
    def __init__(self, project_root: str | Path | None = None) -> None:
        self.project_root = Path(project_root or Path(__file__).resolve().parents[1])
        self.output_dir = self.project_root / "output" / "rag"
        self.documents: list[dict[str, Any]] = []
        self.chunks: list[CodeChunk] = []
        self.chunk_records: list[dict[str, Any]] = []
        self.metadata_map: dict[str, dict[str, Any]] = {}
        self.embedder = create_embedder()
        self.vector_store = VectorStore()

    def build(self) -> None:
        print("[rag] Loading ETL code documents")
        self.documents = load_documents(self.project_root)
        self.chunks = chunk_documents(self.documents)
        self.chunk_records = [chunk.to_dict() for chunk in self.chunks]

        print(f"[rag] Loaded documents : {len(self.documents)}")
        print(f"[rag] Created chunks   : {len(self.chunks)}")
        print(f"[rag] Embedder backend : {self.embedder.name}")
        print(f"[rag] Vector backend   : {self.vector_store.backend}")

        chunk_texts = [chunk.text for chunk in self.chunks]
        vectors = self.embedder.fit_transform(chunk_texts)
        self.vector_store.build(vectors=vectors, records=self.chunk_records)
        self.vector_store.save_manifest(self.output_dir)

        self.metadata_map = extract_metadata(self.documents, self.output_dir)
        (self.output_dir / "chunks.json").write_text(json.dumps(self.chunk_records, indent=2), encoding="utf-8")

    def _metadata_context(self, retrieved_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen_sources: list[str] = []
        context: list[dict[str, Any]] = []
        for result in retrieved_results:
            source_name = result["record"]["source_name"]
            if source_name not in seen_sources:
                seen_sources.append(source_name)
                if source_name in self.metadata_map:
                    context.append(self.metadata_map[source_name])
        return context

    def _generate_with_openai(self, prompt: str) -> str | None:
        api_key = os.getenv("OPENAI_API_KEY")
        if OpenAI is None or not api_key:
            return None

        client = OpenAI(api_key=api_key)
        response = client.responses.create(
            model="gpt-4.1-mini",
            input=prompt,
            temperature=0,
        )
        return response.output_text.strip()

    def _extract_supporting_lines(self, question: str, record: dict[str, Any]) -> list[str]:
        question_terms = [term for term in question.lower().split() if len(term) > 2]
        candidate_lines: list[str] = []

        for line in record["text"].splitlines():
            cleaned = line.strip()
            if not cleaned:
                continue
            if any(term in cleaned.lower() for term in question_terms):
                candidate_lines.append(cleaned)

        if not candidate_lines:
            candidate_lines = [line.strip() for line in record["text"].splitlines() if line.strip()]

        return candidate_lines[:3]

    def _fallback_answer(
        self,
        question: str,
        retrieved_results: list[dict[str, Any]],
        metadata_context: list[dict[str, Any]],
    ) -> str:
        if not retrieved_results:
            return "I could not find enough ETL context to answer the question."

        answer_lines = ["Answer based only on retrieved ETL context:"]
        metadata_sources = ", ".join(item["source_name"] for item in metadata_context) or "none"
        answer_lines.append(f"Relevant source files: {metadata_sources}.")

        for result in retrieved_results[:3]:
            record = result["record"]
            supporting_lines = self._extract_supporting_lines(question, record)
            answer_lines.append(
                (
                    f"- {record['source_name']}::{record.get('function_name', 'module')} "
                    f"(lines {record.get('start_line')}-{record.get('end_line')}) "
                    f"shows: {' | '.join(supporting_lines)}"
                )
            )

        answer_lines.append("If you want an LLM-composed answer, set OPENAI_API_KEY and rerun ask().")
        return "\n".join(answer_lines)

    def ask(self, question: str, top_k: int = 5, use_hybrid: bool = False) -> dict[str, Any]:
        if not self.chunks:
            self.build()

        if use_hybrid:
            retrieved_results = hybrid_retrieve(
                query=question,
                embedder=self.embedder,
                vector_store=self.vector_store,
                metadata_map=self.metadata_map,
                top_k=top_k,
            )
        else:
            retrieved_results = basic_retrieve(
                query=question,
                embedder=self.embedder,
                vector_store=self.vector_store,
                top_k=top_k,
            )

        metadata_context = self._metadata_context(retrieved_results)
        prompt = build_prompt(question, retrieved_results, metadata_context)
        answer = self._generate_with_openai(prompt) or self._fallback_answer(question, retrieved_results, metadata_context)

        unique_sources: list[str] = []
        for result in retrieved_results:
            source_name = result["record"]["source_name"]
            if source_name not in unique_sources:
                unique_sources.append(source_name)

        return {
            "question": question,
            "answer": answer,
            "sources": unique_sources,
            "retrieved_chunks": [
                {
                    "source_name": result["record"]["source_name"],
                    "function_name": result["record"].get("function_name"),
                    "line_range": [result["record"].get("start_line"), result["record"].get("end_line")],
                    "score": round(float(result["score"]), 4),
                    "text": result["record"]["text"],
                }
                for result in retrieved_results
            ],
            "metadata_context": metadata_context,
            "prompt": prompt,
        }


def ask(question: str, top_k: int = 5, use_hybrid: bool = False) -> dict[str, Any]:
    system = ETLRAGSystem()
    return system.ask(question=question, top_k=top_k, use_hybrid=use_hybrid)


if __name__ == "__main__":
    import argparse

    def _print_cli_result(result: dict[str, Any]) -> None:
        divider = "=" * 100
        print(f"\n{divider}")
        print("ANSWER")
        print(divider)
        print(result["answer"])

        print(f"\n{divider}")
        print("SOURCES")
        print(divider)
        for source in result["sources"]:
            print(f"- {source}")

        print(f"\n{divider}")
        print("EVIDENCE")
        print(divider)
        for index, chunk in enumerate(result["retrieved_chunks"], start=1):
            print(
                f"[{index}] {chunk['source_name']}::{chunk.get('function_name', 'module')} "
                f"(lines {chunk['line_range'][0]}-{chunk['line_range'][1]}) score={chunk['score']}"
            )
            print(chunk["text"])
            print("-" * 100)

    parser = argparse.ArgumentParser(description="Ask questions about the ETL pipeline.")
    parser.add_argument("question", type=str, help="Question to ask about the ETL pipeline")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--hybrid", action="store_true", help="Enable metadata-aware hybrid retrieval")
    parser.add_argument("--json", action="store_true", help="Print raw JSON instead of terminal-friendly sections")
    args = parser.parse_args()

    result = ask(args.question, top_k=args.top_k, use_hybrid=args.hybrid)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        _print_cli_result(result)
