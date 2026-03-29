from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np


try:
    import faiss
except ImportError:  # pragma: no cover - optional dependency
    faiss = None


class VectorStore:
    def __init__(self) -> None:
        self.backend = "faiss" if faiss is not None else "numpy"
        self.index = None
        self.vectors: np.ndarray | None = None
        self.records: list[dict[str, Any]] = []

    def build(self, vectors: np.ndarray, records: list[dict[str, Any]]) -> None:
        self.records = records
        self.vectors = vectors.astype("float32")

        if self.backend == "faiss":
            self.index = faiss.IndexFlatIP(self.vectors.shape[1])
            self.index.add(self.vectors)

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> list[dict[str, Any]]:
        if self.vectors is None:
            raise RuntimeError("Vector store has not been built yet.")

        if self.backend == "faiss":
            scores, indices = self.index.search(query_vector.astype("float32"), top_k)
            return [
                {"score": float(score), "record": self.records[index]}
                for score, index in zip(scores[0], indices[0])
                if index >= 0
            ]

        scores = np.dot(self.vectors, query_vector[0])
        ranked_indices = np.argsort(scores)[::-1][:top_k]
        return [{"score": float(scores[index]), "record": self.records[index]} for index in ranked_indices]

    def save_manifest(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "backend": self.backend,
            "record_count": len(self.records),
            "records": [asdict(record) if is_dataclass(record) else record for record in self.records],
        }
        (output_dir / "vector_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
