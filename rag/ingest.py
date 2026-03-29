from __future__ import annotations

from pathlib import Path
from typing import Any


def discover_source_files(project_root: Path) -> list[Path]:
    notebook_files = sorted((project_root / "notebooks").glob("*.py"))
    target_files = notebook_files + [
        project_root / "src" / "utils.py",
        project_root / "master.py",
    ]
    return [path for path in target_files if path.exists()]


def load_documents(project_root: Path) -> list[dict[str, Any]]:
    documents: list[dict[str, Any]] = []

    for path in discover_source_files(project_root):
        text = path.read_text(encoding="utf-8")
        documents.append(
            {
                "source_path": str(path),
                "source_name": path.name,
                "text": text,
                "doc_type": "python_code",
            }
        )

    return documents

