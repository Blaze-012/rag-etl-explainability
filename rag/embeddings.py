from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

# This project uses PyTorch-based sentence-transformers. Disabling TensorFlow
# avoids importing an unnecessary backend that is currently causing DLL issues
# on this machine during model initialization.
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")


try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - optional dependency
    SentenceTransformer = None
    SENTENCE_TRANSFORMERS_IMPORT_ERROR = exc


class Embedder(Protocol):
    name: str

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        ...

    def transform(self, texts: list[str]) -> np.ndarray:
        ...


@dataclass
class TfidfEmbedder:
    name: str = "tfidf-fallback"

    def __post_init__(self) -> None:
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), lowercase=True)

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        matrix = self.vectorizer.fit_transform(texts)
        return normalize(matrix).toarray().astype("float32")

    def transform(self, texts: list[str]) -> np.ndarray:
        matrix = self.vectorizer.transform(texts)
        return normalize(matrix).toarray().astype("float32")


@dataclass
class SentenceTransformerEmbedder:
    model_name: str = "all-MiniLM-L6-v2"
    name: str = "sentence-transformers"

    def __post_init__(self) -> None:
        if SentenceTransformer is None:
            raise ImportError("sentence-transformers is not installed.")
        self.model = SentenceTransformer(self.model_name)

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        embeddings = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(embeddings, dtype="float32")

    def transform(self, texts: list[str]) -> np.ndarray:
        embeddings = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(embeddings, dtype="float32")


def create_embedder(prefer_sentence_transformers: bool = True) -> Embedder:
    if prefer_sentence_transformers and SentenceTransformer is not None:
        return SentenceTransformerEmbedder()
    return TfidfEmbedder()


def sentence_transformers_status() -> dict[str, str | bool | None]:
    if SentenceTransformer is not None:
        return {
            "available": True,
            "error": None,
        }

    error_text = None
    if SENTENCE_TRANSFORMERS_IMPORT_ERROR is not None:
        error_text = f"{SENTENCE_TRANSFORMERS_IMPORT_ERROR.__class__.__name__}: {SENTENCE_TRANSFORMERS_IMPORT_ERROR}"

    return {
        "available": False,
        "error": error_text,
    }
