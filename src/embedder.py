"""Embedding and ChromaDB indexing utilities."""

from __future__ import annotations

from typing import Iterable

import chromadb
from openai import OpenAI

from src.chunker import load_chunks
from src.config import (
    CHROMA_COLLECTION,
    EMBEDDING_MODEL,
    EMBEDDING_PROVIDER,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    VECTORSTORE_DIR,
    ensure_directories,
)
from src.local_embeddings import embed_texts


def _openai_client() -> OpenAI:
    kwargs: dict = {"api_key": OPENAI_API_KEY}
    if OPENAI_BASE_URL:
        kwargs["base_url"] = OPENAI_BASE_URL
    return OpenAI(**kwargs)


def _embed_batch(client: OpenAI, texts: list[str]) -> list[list[float]]:
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [item.embedding for item in response.data]


def _chunk_batches(items: list[dict], batch_size: int) -> Iterable[list[dict]]:
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


def index_chunks(batch_size: int = 64) -> int:
    """Embed chunk payloads and upsert into Chroma collection."""
    ensure_directories()
    chunks = load_chunks()
    if not chunks:
        return 0
    provider = EMBEDDING_PROVIDER.lower()
    if provider == "openai" and not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is required for OpenAI embeddings.")
    client = _openai_client() if provider == "openai" else None
    chroma_client = chromadb.PersistentClient(path=str(VECTORSTORE_DIR))
    collection = chroma_client.get_or_create_collection(name=CHROMA_COLLECTION, metadata={"hnsw:space": "cosine"})

    indexed = 0
    for batch in _chunk_batches(chunks, batch_size=batch_size):
        texts = [item["text"] for item in batch]
        ids = [item["chunk_id"] for item in batch]
        metadatas = [
            {
                "source_url": item.get("source_url", ""),
                "title": item.get("title", ""),
                "category": item.get("category", ""),
                "last_updated": str(item.get("last_updated", "")),
            }
            for item in batch
        ]
        if provider == "openai":
            assert client is not None
            embeddings = _embed_batch(client, texts)
        else:
            embeddings = embed_texts(texts, EMBEDDING_MODEL)

        collection.upsert(
            ids=ids,
            documents=texts,
            metadatas=metadatas,
            embeddings=embeddings,
        )
        indexed += len(batch)
    return indexed
