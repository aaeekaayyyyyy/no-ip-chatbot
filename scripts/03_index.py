"""Stage 3: embed chunks and write vectors to ChromaDB."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.embedder import index_chunks


def main() -> None:
    total = index_chunks()
    print(f"Indexing completed. Upserted chunks: {total}")


if __name__ == "__main__":
    main()
