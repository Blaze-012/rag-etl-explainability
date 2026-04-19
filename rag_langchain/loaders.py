from __future__ import annotations

from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document


def _target_files(project_root: Path) -> list[Path]:
    notebook_files = sorted((project_root / "notebooks").glob("*.py"))
    return [
        *notebook_files,
        project_root / "src" / "utils.py",
        project_root / "master.py",
    ]


def _document_role(path: Path, project_root: Path) -> str:
    relative = path.relative_to(project_root).as_posix()
    if relative.startswith("notebooks/"):
        return "etl_notebook"
    if relative == "src/utils.py":
        return "warehouse_utility"
    if relative == "master.py":
        return "orchestrator"
    return "code"


def load_etl_code_documents(project_root: Path) -> list[Document]:
    """Load ETL code as LangChain Documents.

    The RAG system treats code and comments as first-class documentation because
    the comments explain why transformations exist, not only what the code does.
    """
    documents: list[Document] = []
    for path in _target_files(project_root):
        if not path.exists():
            continue

        loaded_docs = TextLoader(str(path), encoding="utf-8").load()
        for doc in loaded_docs:
            source_name = path.name
            doc.metadata.update(
                {
                    "source_path": str(path),
                    "source_name": source_name,
                    "relative_path": path.relative_to(project_root).as_posix(),
                    "document_role": _document_role(path, project_root),
                }
            )
            documents.append(doc)

    return documents

