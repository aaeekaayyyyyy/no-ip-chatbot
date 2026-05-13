"""Create semantically coherent chunks from processed articles."""

from __future__ import annotations

import json
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import (
    CHUNK_OVERLAP_CHARS,
    CHUNK_SIZE_CHARS,
    DATA_CHUNKS,
    DATA_PROCESSED,
    ensure_directories,
)


def _processed_files(directory: Path = DATA_PROCESSED) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(directory.glob("*.json"))


def build_chunker() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE_CHARS,
        chunk_overlap=CHUNK_OVERLAP_CHARS,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def chunk_documents() -> list[dict]:
    """Read processed article files and split into metadata-rich chunks."""
    splitter = build_chunker()
    all_chunks: list[dict] = []

    for path in _processed_files():
        article = json.loads(path.read_text(encoding="utf-8"))
        text = article.get("text", "").strip()
        if not text:
            continue
        splits = splitter.split_text(text)
        for idx, chunk_text in enumerate(splits):
            all_chunks.append(
                {
                    "chunk_id": f"{path.stem}_chunk_{idx}",
                    "text": chunk_text,
                    "source_url": article.get("url", ""),
                    "title": article.get("title", ""),
                    "category": article.get("category", ""),
                    "last_updated": article.get("last_updated"),
                }
            )
    return all_chunks


def save_chunks(chunks: list[dict], out_dir: Path = DATA_CHUNKS) -> Path:
    ensure_directories()
    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / "chunks.jsonl"
    with output.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(json.dumps(chunk, ensure_ascii=True) + "\n")
    return output


def load_chunks(path: Path | None = None) -> list[dict]:
    source = path or (DATA_CHUNKS / "chunks.jsonl")
    if not source.exists():
        return []
    chunks: list[dict] = []
    with source.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            chunks.append(json.loads(line))
    return chunks
