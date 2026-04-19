from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


def build_faiss_vectorstore(documents: list[Document], embeddings: Embeddings) -> FAISS:
    """Build a LangChain FAISS vector store from chunked ETL code documents."""
    return FAISS.from_documents(documents, embeddings)


def save_faiss_vectorstore(vectorstore: FAISS, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(output_dir / "faiss_index"))


def load_faiss_vectorstore(output_dir: Path, embeddings: Embeddings) -> FAISS | None:
    index_dir = output_dir / "faiss_index"
    if not index_dir.exists():
        return None
    return FAISS.load_local(str(index_dir), embeddings, allow_dangerous_deserialization=True)


def retriever_from_vectorstore(vectorstore: FAISS, top_k: int = 5) -> Any:
    return vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": top_k})

