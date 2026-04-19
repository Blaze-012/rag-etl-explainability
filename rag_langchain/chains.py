from __future__ import annotations

import json
from typing import Any

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_openai import ChatOpenAI

from rag_langchain.config import LangChainRAGConfig


RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are an ETL explainability assistant. Answer only from the provided code context "
                "and metadata. If the context is insufficient, say what is missing. Cite source files "
                "and explain transformations step by step."
            ),
        ),
        (
            "human",
            (
                "Question:\n{question}\n\n"
                "Retrieved code context:\n{context}\n\n"
                "Structured metadata:\n{metadata_context}\n\n"
                "Return a concise but technical answer with source citations."
            ),
        ),
    ]
)


def format_documents(docs: list[Document]) -> str:
    blocks: list[str] = []
    for index, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source_name", "unknown")
        start_line = doc.metadata.get("start_line")
        end_line = doc.metadata.get("end_line")
        blocks.append(
            (
                f"[{index}] Source: {source}, lines {start_line}-{end_line}\n"
                f"{doc.page_content}"
            )
        )
    return "\n\n---\n\n".join(blocks)


def format_metadata(metadata_context: list[dict[str, Any]]) -> str:
    return json.dumps(metadata_context, indent=2)


def create_answer_chain(config: LangChainRAGConfig):
    if not config.api_key:
        raise ValueError("OpenAI API key is missing. Create secrets/openai.secrets.json first.")

    llm = ChatOpenAI(model=config.chat_model, api_key=config.api_key, temperature=0)
    return RAG_PROMPT | llm | StrOutputParser()


def create_retrieval_augmented_chain(retriever: Any, answer_chain: Any, metadata_resolver: Any):
    """Create an LCEL chain that retrieves, formats context, and generates an answer."""
    retrieve_docs = RunnableLambda(lambda question: retriever.invoke(question))

    return (
        {
            "question": RunnablePassthrough(),
            "docs": retrieve_docs,
        }
        | RunnableLambda(
            lambda values: {
                "question": values["question"],
                "docs": values["docs"],
                "context": format_documents(values["docs"]),
                "metadata_context": format_metadata(metadata_resolver(values["docs"])),
            }
        )
        | {
            "answer": answer_chain,
            "docs": RunnableLambda(lambda values: values["docs"]),
            "metadata_context": RunnableLambda(lambda values: metadata_resolver(values["docs"])),
        }
    )

