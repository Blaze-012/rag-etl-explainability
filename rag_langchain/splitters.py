from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import PythonCodeTextSplitter, RecursiveCharacterTextSplitter


def _line_span(source_text: str, chunk_text: str) -> tuple[int | None, int | None]:
    start_index = source_text.find(chunk_text)
    if start_index < 0:
        return None, None

    start_line = source_text[:start_index].count("\n") + 1
    end_line = start_line + chunk_text.count("\n")
    return start_line, end_line


def split_code_documents(
    documents: list[Document],
    chunk_size: int = 1200,
    chunk_overlap: int = 180,
) -> list[Document]:
    """Split code into LangChain Documents suitable for retrieval.

    `PythonCodeTextSplitter` keeps functions and code blocks together better
    than arbitrary line splitting. The fallback splitter protects the pipeline
    if a file contains syntax or formatting that the code splitter dislikes.
    """
    code_splitter = PythonCodeTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    fallback_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    chunks: list[Document] = []
    for document in documents:
        try:
            split_docs = code_splitter.split_documents([document])
        except Exception:
            split_docs = fallback_splitter.split_documents([document])

        for chunk_index, chunk in enumerate(split_docs):
            start_line, end_line = _line_span(document.page_content, chunk.page_content)
            chunk.metadata.update(
                {
                    "chunk_id": f"{document.metadata['source_name']}::chunk_{chunk_index}",
                    "chunk_index": chunk_index,
                    "start_line": start_line,
                    "end_line": end_line,
                }
            )
            chunks.append(chunk)

    return chunks

