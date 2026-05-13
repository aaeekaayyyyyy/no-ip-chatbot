"""Vector and optional hybrid retrieval over ChromaDB chunks."""

from __future__ import annotations

from typing import Any

import chromadb
from openai import OpenAI
from rank_bm25 import BM25Okapi

from src.config import (
    CHROMA_COLLECTION,
    EMBEDDING_MODEL,
    EMBEDDING_PROVIDER,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    RETRIEVAL_CANDIDATE_K,
    TOP_K,
    USE_HYBRID_RETRIEVAL,
    VECTORSTORE_DIR,
)
from src.local_embeddings import embed_texts


def _openai_client() -> OpenAI:
    kwargs: dict[str, Any] = {"api_key": OPENAI_API_KEY}
    if OPENAI_BASE_URL:
        kwargs["base_url"] = OPENAI_BASE_URL
    return OpenAI(**kwargs)


def _embed_query(text: str) -> list[float]:
    provider = EMBEDDING_PROVIDER.lower()
    if provider == "openai":
        if not OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is required for OpenAI retrieval.")
        client = _openai_client()
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=text)
        return response.data[0].embedding
    return embed_texts([text], EMBEDDING_MODEL)[0]


def _lexical_rerank(question: str, chunks: list[dict], top_k: int) -> list[dict]:
    tokenized_docs = [chunk["text"].lower().split() for chunk in chunks]
    bm25 = BM25Okapi(tokenized_docs)
    scores = bm25.get_scores(question.lower().split())
    scored = sorted(zip(chunks, scores), key=lambda pair: pair[1], reverse=True)[:top_k]

    ranked: list[dict] = []
    for item, bm25_score in scored:
        copy_item = dict(item)
        # Blend lexical and semantic confidence for stability.
        copy_item["score"] = (copy_item.get("score", 0.0) * 0.65) + (float(bm25_score) * 0.35)
        ranked.append(copy_item)
    return ranked


def retrieve(
    question: str,
    top_k: int = TOP_K,
    use_hybrid: bool = USE_HYBRID_RETRIEVAL,
    category_filter: str | None = None,
) -> list[dict]:
    """Retrieve top chunks with score and metadata."""
    chroma_client = chromadb.PersistentClient(path=str(VECTORSTORE_DIR))
    collection = chroma_client.get_or_create_collection(name=CHROMA_COLLECTION)

    query_embedding = _embed_query(question)
    where = {"category": category_filter} if category_filter else None
    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=max(top_k, RETRIEVAL_CANDIDATE_K),
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]
    ids = result.get("ids", [[]])[0]

    chunks: list[dict] = []
    for idx, doc in enumerate(documents):
        distance = float(distances[idx]) if idx < len(distances) else 1.0
        semantic_score = 1 / (1 + max(distance, 0.0))
        chunks.append(
            {
                "id": ids[idx] if idx < len(ids) else f"chunk_{idx}",
                "text": doc,
                "metadata": metadatas[idx] if idx < len(metadatas) else {},
                "distance": distance,
                "score": semantic_score,
            }
        )

    if use_hybrid and chunks:
        chunks = _lexical_rerank(question, chunks, top_k=top_k)
    else:
        chunks = chunks[:top_k]

    return chunks
