"""Crawl No-IP support pages and persist raw/processed artifacts."""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup, FeatureNotFound

from src.config import (
    CRAWL_DELAY_SECONDS,
    DATA_PROCESSED,
    DATA_RAW,
    MAX_ARTICLES,
    MAX_CRAWL_PAGES,
    SUPPORT_BASE_URL,
    ensure_directories,
)


@dataclass
class ScrapedArticle:
    """Normalized article payload used for downstream chunking."""

    url: str
    title: str
    category: str
    last_updated: str | None
    scraped_at: str
    text: str
    raw_file: str

    def to_dict(self) -> dict[str, str | None]:
        return {
            "url": self.url,
            "title": self.title,
            "category": self.category,
            "last_updated": self.last_updated,
            "scraped_at": self.scraped_at,
            "text": self.text,
            "raw_file": self.raw_file,
        }


def _safe_name(value: str) -> str:
    base = re.sub(r"[^a-zA-Z0-9_-]+", "_", value).strip("_")
    return (base or "document")[:120]


def slug_from_url(url: str) -> str:
    parsed = urlparse(url)
    path = parsed.path.strip("/") or "index"
    suffix = hashlib.sha256(url.encode("utf-8")).hexdigest()[:10]
    return f"{_safe_name(path)}_{suffix}"


def fetch_html(url: str, session: requests.Session) -> str | None:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (compatible; no-ip-support-chatbot/1.0; "
            "educational-crawler)"
        )
    }
    try:
        response = session.get(url, headers=headers, timeout=25)
        if response.status_code != 200:
            return None
        return response.text
    except requests.RequestException:
        return None


def _normalize_url(url: str) -> str:
    parsed = urlparse(url)
    path = parsed.path or "/"
    if path != "/":
        path = path.rstrip("/")
    return f"{parsed.scheme}://{parsed.netloc}{path}"


def _build_soup(html: str) -> BeautifulSoup:
    try:
        return BeautifulSoup(html, "lxml")
    except FeatureNotFound:
        return BeautifulSoup(html, "html.parser")


def _path_segments(url: str) -> list[str]:
    return [segment for segment in urlparse(url).path.split("/") if segment]


def is_kb_section_url(url: str) -> bool:
    segments = _path_segments(url)
    return len(segments) >= 4 and segments[:3] == ["support", "knowledgebase", "section"]


def is_kb_archive_url(url: str) -> bool:
    path = urlparse(url).path.rstrip("/")
    return path in {"/support/knowledgebase", "/support"}


def is_kb_article_url(url: str) -> bool:
    segments = _path_segments(url)
    if len(segments) >= 2 and segments[:2] == ["support", "faq"]:
        return len(segments) > 2

    if len(segments) < 3 or segments[:2] != ["support", "knowledgebase"]:
        return False
    if segments[2] == "section":
        return False
    if segments[-2:] and segments[-2] == "page":
        return False
    return len(segments) >= 3


def _normalize_category(text: str) -> str:
    value = text.strip().lower()
    value = value.replace("&", "and")
    value = re.sub(r"[^a-z0-9]+", "-", value).strip("-")
    return value or "general"


def discover_support_links(html: str, page_url: str) -> set[str]:
    soup = _build_soup(html)
    links: set[str] = set()
    for anchor in soup.find_all("a", href=True):
        href = anchor["href"].strip()
        full = urljoin(page_url, href).split("#")[0]
        parsed = urlparse(full)
        if not parsed.netloc.endswith("noip.com"):
            continue
        if "/support" not in parsed.path:
            continue
        if parsed.scheme not in {"http", "https"}:
            continue
        normalized = _normalize_url(full)
        path = urlparse(normalized).path
        if path.startswith("/support/knowledgebase") or path.startswith("/support/faq"):
            links.add(normalized)
    return links


def clean_text(soup: BeautifulSoup) -> str:
    for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "form"]):
        tag.decompose()

    article_root = (
        soup.select_one("main")
        or soup.select_one("article")
        or soup.select_one('[role="main"]')
        or soup.body
        or soup
    )
    lines = [line.strip() for line in article_root.get_text("\n").splitlines()]
    cleaned = "\n".join(line for line in lines if line)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def infer_category(url: str, soup: BeautifulSoup) -> str:
    if is_kb_section_url(url):
        section_slug = _path_segments(url)[3]
        return _normalize_category(section_slug)

    breadcrumbs = [node.get_text(" ", strip=True) for node in soup.select("#breadcrumbs a")]
    breadcrumb_lower = [item.lower() for item in breadcrumbs]
    if "knowledge base" in breadcrumb_lower:
        idx = breadcrumb_lower.index("knowledge base")
        if idx + 1 < len(breadcrumbs):
            return _normalize_category(breadcrumbs[idx + 1])

    current_category = soup.select_one("li.current-st_kb-parent > a, li.current-st_kb-ancestor > a")
    if current_category:
        label = current_category.get_text(" ", strip=True)
        if label and label.lower() != "knowledge base":
            return _normalize_category(label)

    if "/support/faq/" in url:
        return "faq"
    return "general"


def parse_article(url: str, html: str, raw_file: Path) -> ScrapedArticle | None:
    if not is_kb_article_url(url):
        return None

    soup = _build_soup(html)
    title = ""
    for selector in ("h1", "title", "meta[property='og:title']"):
        node = soup.select_one(selector)
        if not node:
            continue
        title = node.get_text(" ", strip=True) if selector != "meta[property='og:title']" else node.get("content", "")
        if title:
            break

    text = clean_text(soup)
    if len(text) < 200:
        return None

    last_updated = None
    time_node = soup.select_one("time")
    if time_node:
        last_updated = time_node.get("datetime") or time_node.get_text(" ", strip=True)

    return ScrapedArticle(
        url=url,
        title=title or "Untitled Support Article",
        category=infer_category(url, soup),
        last_updated=last_updated,
        scraped_at=datetime.now(timezone.utc).isoformat(),
        text=text,
        raw_file=str(raw_file.relative_to(DATA_RAW.parent)),
    )


def save_raw_html(url: str, html: str, out_dir: Path = DATA_RAW) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{slug_from_url(url)}.html"
    path.write_text(html, encoding="utf-8")
    return path


def save_processed_article(article: ScrapedArticle, out_dir: Path = DATA_PROCESSED) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = slug_from_url(article.url)
    path = out_dir / f"{slug}.json"
    path.write_text(json.dumps(article.to_dict(), ensure_ascii=True, indent=2), encoding="utf-8")
    return path


def crawl_support(
    start_url: str = SUPPORT_BASE_URL,
    max_pages: int = MAX_CRAWL_PAGES,
    max_articles: int = MAX_ARTICLES,
    delay_seconds: float = CRAWL_DELAY_SECONDS,
) -> list[ScrapedArticle]:
    """Breadth-first crawl from support home and persist artifacts."""
    ensure_directories()
    session = requests.Session()
    queue: list[str] = [_normalize_url(start_url), _normalize_url(f"{start_url.rstrip('/')}/knowledgebase")]
    seen: set[str] = set()
    articles: list[ScrapedArticle] = []
    queued: set[str] = set(queue)

    while queue and len(seen) < max_pages and len(articles) < max_articles:
        url = queue.pop(0)
        queued.discard(url)
        if url in seen:
            continue
        seen.add(url)

        html = fetch_html(url, session)
        if not html:
            continue

        raw_path = save_raw_html(url, html)
        parsed = parse_article(url, html, raw_path)
        if parsed is not None:
            save_processed_article(parsed)
            articles.append(parsed)

        discovered = sorted(
            discover_support_links(html, page_url=url),
            key=lambda item: (
                0
                if is_kb_section_url(item)
                else 1
                if is_kb_archive_url(item)
                else 2
                if is_kb_article_url(item)
                else 3
            ),
        )
        for link in discovered:
            if link not in seen and link not in queued:
                queue.append(link)
                queued.add(link)

        if delay_seconds > 0:
            time.sleep(delay_seconds)

    return articles


def load_processed_articles(directory: Path = DATA_PROCESSED) -> Iterable[dict]:
    """Load saved processed article JSON files."""
    if not directory.exists():
        return []
    items = []
    for path in sorted(directory.glob("*.json")):
        try:
            items.append(json.loads(path.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            continue
    return items
