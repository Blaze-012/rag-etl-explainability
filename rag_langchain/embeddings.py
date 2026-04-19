from __future__ import annotations

from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from rag_langchain.config import LangChainRAGConfig


class LocalTfidfEmbeddings(Embeddings):
    """LangChain-compatible local fallback for offline development."""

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
            raise RuntimeError("Local TF-IDF embeddings must be fit before querying.")
        matrix = self.vectorizer.transform([text])
        return normalize(matrix).toarray().astype("float32")[0].tolist()


def create_openai_embeddings(config: LangChainRAGConfig) -> OpenAIEmbeddings:
    if not config.api_key:
        raise ValueError("OpenAI API key is missing. Create secrets/openai.secrets.json first.")

    # Disabling token pre-checks avoids extra tokenizer downloads and lets the
    # OpenAI API handle input validation directly for this small code corpus.
    return OpenAIEmbeddings(
        model=config.embedding_model,
        api_key=config.api_key,
        tiktoken_enabled=False,
        check_embedding_ctx_length=False,
    )


def create_fallback_embeddings() -> LocalTfidfEmbeddings:
    return LocalTfidfEmbeddings()

