from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover - optional dependency
    SentenceTransformer = None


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
