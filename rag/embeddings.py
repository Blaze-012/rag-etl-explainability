from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


class LangChainTfidfEmbeddings(Embeddings):
    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), lowercase=True)
        self._is_fit = False

    def fit(self, texts: list[str]) -> None:
        self.vectorizer.fit(texts)
        self._is_fit = True

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not self._is_fit:
            self.fit(texts)
        matrix = self.vectorizer.transform(texts)
        return normalize(matrix).toarray().astype("float32").tolist()

    def embed_query(self, text: str) -> list[float]:
        if not self._is_fit:
            raise RuntimeError("TF-IDF embeddings must be fit before querying.")
        matrix = self.vectorizer.transform([text])
        return normalize(matrix).toarray().astype("float32")[0].tolist()


@dataclass
class EmbedderAdapter:
    name: str
    embedding_model: Embeddings
    backend_type: str
    initialization_error: str | None = None

    def fit(self, texts: list[str]) -> None:
        fit_method = getattr(self.embedding_model, "fit", None)
        if callable(fit_method):
            fit_method(texts)


def create_tfidf_fallback(reason: str | None = None) -> EmbedderAdapter:
    return EmbedderAdapter(
        name="langchain-tfidf-fallback",
        embedding_model=LangChainTfidfEmbeddings(),
        backend_type="tfidf-fallback",
        initialization_error=reason,
    )


def create_embedder(openai_settings: dict[str, Any] | None = None) -> EmbedderAdapter:
    settings = openai_settings or {}
    api_key = settings.get("api_key")
    embedding_model_name = settings.get("embedding_model", "text-embedding-3-small")

    if api_key:
        try:
            model = OpenAIEmbeddings(
                model=embedding_model_name,
                api_key=api_key,
                tiktoken_enabled=False,
                check_embedding_ctx_length=False,
                openai_proxy=settings.get("openai_proxy"),
            )
            return EmbedderAdapter(
                name="langchain-openai",
                embedding_model=model,
                backend_type="openai-embeddings",
            )
        except Exception as exc:
            return create_tfidf_fallback(f"{exc.__class__.__name__}: {exc}")

    return create_tfidf_fallback("No OpenAI API key available for embeddings.")


def sentence_transformers_status() -> dict[str, str | bool | None]:
    return {
        "available": False,
        "error": "Sentence-transformers is no longer the primary embedding backend. The system now prefers LangChain OpenAI embeddings.",
    }
