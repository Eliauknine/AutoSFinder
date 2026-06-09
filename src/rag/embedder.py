"""
Embedding model wrapper for RAG.

Supports both sentence-transformers (local) and OpenAI (remote) embeddings.
Configuration is read from src.config.
"""
import numpy as np
from typing import List

from src.config import EMBEDDING_PROVIDER, EMBEDDING_MODEL


class EmbeddingModel:
    """Unified embedding interface supporting multiple backends.

    Attributes:
        provider: 'sentence-transformers' or 'openai'
        model_name: The model identifier
        _model: The underlying model instance (lazy-loaded)
    """

    def __init__(self, provider=None, model_name=None):
        self.provider = provider or EMBEDDING_PROVIDER
        self.model_name = model_name or EMBEDDING_MODEL
        self._model = None

    @property
    def model(self):
        """Lazy-load the embedding model on first use."""
        if self._model is None:
            self._model = self._load_model()
        return self._model

    def _load_model(self):
        """Load the appropriate embedding backend."""
        if self.provider == "openai":
            from openai import OpenAI
            from src.config import OPENAI_API_KEY, OPENAI_BASE_URL
            client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
            return {"type": "openai", "client": client}
        else:
            # Default: sentence-transformers
            from sentence_transformers import SentenceTransformer
            print(f"Loading embedding model: {self.model_name} ...")
            model = SentenceTransformer(self.model_name)
            print("Embedding model loaded.")
            return {"type": "sentence-transformers", "model": model}

    def embed_text(self, text: str) -> List[float]:
        """Embed a single text string.

        Args:
            text: The text to embed.

        Returns:
            A list of floats representing the embedding vector.
        """
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Embed a batch of text strings.

        Args:
            texts: List of text strings to embed.

        Returns:
            List of embedding vectors, each a list of floats.
        """
        if not texts:
            return []

        if self.model["type"] == "openai":
            return self._embed_openai(texts)
        else:
            return self._embed_sentence_transformers(texts)

    def _embed_sentence_transformers(self, texts: List[str]) -> List[List[float]]:
        """Embed using sentence-transformers."""
        embeddings = self.model["model"].encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return embeddings.tolist()

    def _embed_openai(self, texts: List[str]) -> List[List[float]]:
        """Embed using OpenAI embeddings API."""
        response = self.model["client"].embeddings.create(
            model=self.model_name,
            input=texts,
        )
        return [item.embedding for item in response.data]

    @property
    def dimension(self) -> int:
        """Return the embedding vector dimension."""
        return len(self.embed_text("test"))
