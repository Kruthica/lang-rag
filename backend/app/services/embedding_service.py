"""Embedding model factory with a process-wide cache."""

import hashlib
import re
from pathlib import Path
from math import sqrt
from typing import Dict, List, Optional

from langchain_core.embeddings import Embeddings

from app.core.config import Settings, get_settings

_BACKEND_DIR = Path(__file__).resolve().parents[2]
_LOCAL_EMBED_DIR = _BACKEND_DIR / "downloaded_embed_model"
_EMBEDDER_CACHE: Dict[str, Embeddings] = {}


class HashEmbeddings(Embeddings):
    """Small dependency-free fallback suitable for memory-constrained hosts."""

    dimensions = 384

    def _embed(self, text: str) -> List[float]:
        vector = [0.0] * self.dimensions
        tokens = re.findall(r"\w+", text.lower())
        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[index] += sign
        magnitude = sqrt(sum(value * value for value in vector))
        return [value / magnitude for value in vector] if magnitude else vector

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)


class LocalSentenceTransformerEmbeddings(Embeddings):
    """Normalized SentenceTransformer wrapper using local downloaded weights."""

    def __init__(self, model_path: str, local_files_only: bool = False):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(
            model_path,
            local_files_only=local_files_only,
        )

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        vectors = self._model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vector.tolist() for vector in vectors]

    def embed_query(self, text: str) -> List[float]:
        vector = self._model.encode(
            [text],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        return vector.tolist()


def active_embedding_provider_id(settings: Optional[Settings] = None) -> str:
    """Return a canonical identifier for the configured embedding backend."""
    cfg = settings or get_settings()
    provider = (cfg.embedding_provider or "hash").strip().lower()
    if provider in {"local", "bge", "sentence-transformers"}:
        if _LOCAL_EMBED_DIR.exists():
            return "local:bge-small-en-v1.5"
        return "huggingface:all-MiniLM-L6-v2"
    if provider == "huggingface":
        return "huggingface:all-MiniLM-L6-v2"
    return "hash"


def get_embeddings(settings: Optional[Settings] = None) -> Embeddings:
    """Return a cached embedding instance for the active provider."""
    provider_id = active_embedding_provider_id(settings)
    if provider_id in _EMBEDDER_CACHE:
        return _EMBEDDER_CACHE[provider_id]

    if provider_id == "local:bge-small-en-v1.5":
        embedder: Embeddings = LocalSentenceTransformerEmbeddings(
            str(_LOCAL_EMBED_DIR),
            local_files_only=True,
        )
    elif provider_id == "huggingface:all-MiniLM-L6-v2":
        from langchain_community.embeddings import HuggingFaceEmbeddings

        embedder = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
    else:
        embedder = HashEmbeddings()

    _EMBEDDER_CACHE[provider_id] = embedder
    return embedder
