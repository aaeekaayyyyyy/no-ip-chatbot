"""Stage 1: scrape No-IP support pages into raw + processed data."""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.scraper import crawl_support


def main() -> None:
    articles = crawl_support()
    print(f"Scrape completed. Processed articles: {len(articles)}")


if __name__ == "__main__":
    main()
