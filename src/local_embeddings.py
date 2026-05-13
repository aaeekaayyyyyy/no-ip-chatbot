"""Utilities for local embedding generation using sentence-transformers."""

from __future__ import annotations

from functools import lru_cache

from sentence_transformers import SentenceTransformer


DEFAULT_LOCAL_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LOCAL_MODEL_ALIASES = {
    "text-embedding-3-small": DEFAULT_LOCAL_MODEL,
    "text-embedding-3-large": "BAAI/bge-small-en-v1.5",
}


def _resolve_model_name(model_name: str) -> str:
    cleaned = model_name.strip()
    if not cleaned:
        return DEFAULT_LOCAL_MODEL
    lowered = cleaned.lower()
    if lowered in LOCAL_MODEL_ALIASES:
        return LOCAL_MODEL_ALIASES[lowered]
    if lowered.startswith("text-embedding-"):
        # Prevent OpenAI model names from being treated as HF repo IDs.
        return DEFAULT_LOCAL_MODEL
    return cleaned


@lru_cache(maxsize=1)
def _get_model(model_name: str) -> SentenceTransformer:
    resolved_name = _resolve_model_name(model_name)
    return SentenceTransformer(resolved_name)


def embed_texts(texts: list[str], model_name: str) -> list[list[float]]:
    """Embed texts with local sentence-transformers model."""
    model = _get_model(model_name)
    vectors = model.encode(
        texts,
        batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vectors.tolist()
