from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from rag_langchain.chains import create_answer_chain, create_retrieval_augmented_chain
from rag_langchain.config import LangChainRAGConfig, load_config
from rag_langchain.embeddings import create_fallback_embeddings, create_openai_embeddings
from rag_langchain.loaders import load_etl_code_documents
from rag_langchain.metadata import extract_document_metadata, metadata_context_for_docs
from rag_langchain.splitters import split_code_documents
from rag_langchain.usage import OpenAIUsageCallback, build_usage_summary, record_usage
from rag_langchain.vectorstore import build_faiss_vectorstore, retriever_from_vectorstore, save_faiss_vectorstore


class LangChainETLRAG:
    """LangChain-native RAG system for explaining ETL pipeline code."""

    def __init__(self, project_root: str | Path | None = None) -> None:
        self.config = load_config(project_root)
        self.documents: list[Document] = []
        self.chunks: list[Document] = []
        self.metadata_map: dict[str, dict[str, Any]] = {}
        self.vectorstore = None
        self.embedding_backend = "not-built"
        self.embedding_fallback_reason: str | None = None

    def build(self, top_k: int = 5) -> None:
        print("[rag_langchain] Loading ETL code through LangChain document loaders")
        self.documents = load_etl_code_documents(self.config.project_root)
        self.metadata_map = extract_document_metadata(self.documents, self.config.output_dir)
        self.chunks = split_code_documents(
            self.documents,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )

        print(f"[rag_langchain] Loaded documents : {len(self.documents)}")
        print(f"[rag_langchain] Created chunks   : {len(self.chunks)}")
        print(f"[rag_langchain] Secrets found     : {self.config.secrets_file_found}")
        print(f"[rag_langchain] Chat model        : {self.config.chat_model}")
        print(f"[rag_langchain] Embedding model   : {self.config.embedding_model}")

        try:
            embeddings = create_openai_embeddings(self.config)
            self.vectorstore = build_faiss_vectorstore(self.chunks, embeddings)
            self.embedding_backend = "langchain-openai-embeddings"
        except Exception as exc:
            self.embedding_fallback_reason = f"{exc.__class__.__name__}: {exc}"
            print(f"[rag_langchain] OpenAI embeddings unavailable: {self.embedding_fallback_reason}")
            print("[rag_langchain] Falling back to LangChain-compatible local TF-IDF embeddings")
            embeddings = create_fallback_embeddings()
            embeddings.fit([chunk.page_content for chunk in self.chunks])
            self.vectorstore = build_faiss_vectorstore(self.chunks, embeddings)
            self.embedding_backend = "langchain-tfidf-fallback"

        save_faiss_vectorstore(self.vectorstore, self.config.output_dir)
        print(f"[rag_langchain] Embedding backend : {self.embedding_backend}")
        print("[rag_langchain] Vector store      : LangChain FAISS")

    def _fallback_answer(self, question: str, docs: list[Document]) -> str:
        if not docs:
            return "I could not retrieve enough ETL context to answer this question."

        lines = ["Answer based only on retrieved LangChain documents:"]
        for doc in docs[:3]:
            source = doc.metadata.get("source_name", "unknown")
            start_line = doc.metadata.get("start_line")
            end_line = doc.metadata.get("end_line")
            first_lines = [line.strip() for line in doc.page_content.splitlines() if line.strip()][:3]
            lines.append(f"- {source} lines {start_line}-{end_line}: {' | '.join(first_lines)}")
        return "\n".join(lines)

    def ask(self, question: str, top_k: int = 5) -> dict[str, Any]:
        if self.vectorstore is None:
            self.build(top_k=top_k)

        retriever = retriever_from_vectorstore(self.vectorstore, top_k=top_k)
        usage_callback = OpenAIUsageCallback()

        try:
            answer_chain = create_answer_chain(self.config)
            rag_chain = create_retrieval_augmented_chain(
                retriever=retriever,
                answer_chain=answer_chain,
                metadata_resolver=lambda docs: metadata_context_for_docs(docs, self.metadata_map),
            )
            result = rag_chain.invoke(question, config={"callbacks": [usage_callback]})
            answer = result["answer"]
            docs = result["docs"]
            metadata_context = result["metadata_context"]
        except Exception as exc:
            print(f"[rag_langchain] Answer chain failed: {exc.__class__.__name__}: {exc}")
            print("[rag_langchain] Falling back to retrieved evidence summary")
            docs = retriever.invoke(question)
            metadata_context = metadata_context_for_docs(docs, self.metadata_map)
            answer = self._fallback_answer(question, docs)

        usage = record_usage(build_usage_summary(usage_callback, self.config), self.config.output_dir)

        return {
            "question": question,
            "answer": answer,
            "sources": sorted({doc.metadata.get("source_name", "unknown") for doc in docs}),
            "retrieved_chunks": [
                {
                    "source_name": doc.metadata.get("source_name"),
                    "chunk_id": doc.metadata.get("chunk_id"),
                    "line_range": [doc.metadata.get("start_line"), doc.metadata.get("end_line")],
                    "text": doc.page_content,
                }
                for doc in docs
            ],
            "metadata_context": metadata_context,
            "embedding_backend": self.embedding_backend,
            "embedding_fallback_reason": self.embedding_fallback_reason,
            "openai_usage": usage,
        }


def ask(question: str, top_k: int = 5, project_root: str | Path | None = None) -> dict[str, Any]:
    return LangChainETLRAG(project_root=project_root).ask(question=question, top_k=top_k)


def _print_cli_result(result: dict[str, Any]) -> None:
    divider = "=" * 100
    print(f"\n{divider}")
    print("ANSWER")
    print(divider)
    print(result["answer"])

    print(f"\n{divider}")
    print("RUNTIME")
    print(divider)
    print(f"Embedding backend: {result.get('embedding_backend')}")
    if result.get("embedding_fallback_reason"):
        print(f"Fallback reason: {result.get('embedding_fallback_reason')}")

    usage = result.get("openai_usage", {})
    currency = usage.get("currency", "INR")
    print(f"OpenAI provider: {usage.get('provider')}")
    print(f"Model: {usage.get('model')}")
    print(f"Input tokens: {usage.get('input_tokens')}")
    print(f"Output tokens: {usage.get('output_tokens')}")
    print(f"Estimated cost ({currency}): {usage.get('estimated_cost')}")
    print(f"Estimated remaining credit ({currency}): {usage.get('estimated_remaining_credit')}")

    print(f"\n{divider}")
    print("SOURCES")
    print(divider)
    for source in result["sources"]:
        print(f"- {source}")

    print(f"\n{divider}")
    print("EVIDENCE")
    print(divider)
    for index, chunk in enumerate(result["retrieved_chunks"], start=1):
        print(f"[{index}] {chunk['source_name']} {chunk['line_range']}")
        print(chunk["text"])
        print("-" * 100)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="LangChain-native ETL RAG CLI")
    parser.add_argument("question", type=str)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    response = ask(args.question, top_k=args.top_k)
    if args.json:
        print(json.dumps(response, indent=2))
    else:
        _print_cli_result(response)

