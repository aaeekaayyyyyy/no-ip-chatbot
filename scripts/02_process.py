"""Stage 2: process scraped articles into chunked documents."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.chunker import chunk_documents, save_chunks


def main() -> None:
    chunks = chunk_documents()
    output = save_chunks(chunks)
    print(f"Chunking completed. Chunks: {len(chunks)} -> {output}")


if __name__ == "__main__":
    main()
