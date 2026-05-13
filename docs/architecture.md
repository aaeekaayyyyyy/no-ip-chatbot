# No-IP AI Support Chatbot Architecture

## System objective

Provide grounded, citation-backed answers to No-IP support questions using a retrieval-augmented generation pipeline over `noip.com/support` content.

## End-to-end data flow

```mermaid
flowchart TD
    supportSite[NoIPSupportPages] --> scraper[Scraper]
    scraper --> rawHtml[RawHTMLFiles]
    scraper --> processedDocs[ProcessedArticleJSON]
    processedDocs --> chunker[RecursiveTextSplitter]
    chunker --> chunkJsonl[ChunkJSONL]
    chunkJsonl --> embedder[EmbeddingIndexer]
    embedder --> chroma[ChromaDBPersistentStore]
    userQuestion[UserQuestion] --> retriever[RetrieverVectorOrHybrid]
    chroma --> retriever
    retriever --> generator[GroundedLLMGenerator]
    generator --> streamlit[StreamlitChatUI]
```

## Components

- `src/scraper.py`: crawl + parse No-IP support pages, save raw HTML + normalized article JSON.
- `src/chunker.py`: split article text into overlapping chunks with metadata.
- `src/embedder.py`: generate embeddings and upsert vectors + metadata into ChromaDB.
- `src/retriever.py`: query Chroma by embedding and optionally rerank with BM25.
- `src/generator.py`: grounded prompting and model calls (OpenAI or Anthropic).
- `src/chain.py`: layered **support funnel** (policy → social → scope → retrieve → optional low-confidence clarify / LLM intent router → generate).
- `src/policy.py`: deterministic gate for obvious prompt-injection phrasing and oversized input.
- `src/intent_guard.py`: off-topic / non–No-IP heuristic (optional Ollama assist).
- `src/intent_router.py`: optional Ollama JSON **routing only** when retrieval is weak (greeting, farewell, frustration, clarify, support + one query rewrite).
- `src/conversation.py`: greeting/farewell detection, vague follow-up handling, retrieval query expansion from thread.
- `app/streamlit_app.py`: user-facing chat UI and source rendering.
- `eval/evaluate.py`: evaluation runner with RAGAS (or heuristic fallback).

## Trust and safety constraints

- **Layered funnel** (`chain.ask`): cheap deterministic checks before retrieval; LLM intent only when `INTENT_USE_LLM=true` and retrieval is empty or below `RETRIEVAL_SCORE_THRESHOLD`; optional `LOW_CONFIDENCE_ASK_FIRST` skips synthesis and returns KB-grounded follow-up prompts only.
- Prompt policy: generator answers only from retrieved context snippets (`generator.py`).
- Source attribution: each answer is expected to include `[S#]` citation markers.
- Fallback behavior: low confidence, refusals, or repeated low-confidence streaks (`LOW_CONF_HANDOFF_TRAILING_COUNT`) can route to human contact messaging.
- Metadata traceability: each chunk preserves source URL/title/category.

Environment flags for the funnel are documented in `.env.example`.

## Storage layout

- `data/raw/`: raw HTML snapshots from crawl stage.
- `data/processed/`: normalized article JSON payloads.
- `data/chunks/chunks.jsonl`: chunk documents with metadata.
- `vectorstore/`: Chroma persistence directory.
- `eval/results/`: timestamped evaluation reports.
