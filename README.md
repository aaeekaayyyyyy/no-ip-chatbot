# No-IP AI Support Chatbot (RAG)

AI-powered support assistant for No-IP built with a Retrieval-Augmented Generation (RAG) architecture over `noip.com/support`.

## What this does

- Scrapes No-IP support pages.
- Cleans and chunks article content with metadata.
- Embeds chunks into ChromaDB.
- Retrieves relevant chunks for user questions.
- Generates grounded responses with source citations.
- Evaluates quality with RAGAS metrics.

## Project layout

- `src/`: core ingestion, processing, retrieval, and generation modules.
- `scripts/`: staged pipeline runners.
- `app/streamlit_app.py`: chat UI.
- `data/`: raw, processed, and chunked artifacts.
- `vectorstore/`: local ChromaDB persistence (gitignored).
- `eval/`: benchmark dataset + evaluation script + result artifacts.
- `docs/`: architecture and handoff documentation.

## Quick start

1. Create and activate a virtual environment.
2. Install dependencies.
3. Configure env vars.
4. Run the indexing pipeline.
5. Launch the Streamlit app.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# Start local Ollama model (free local generation)
ollama serve
ollama pull llama3.2:3b

# Optional: if you already scraped older artifacts and changed scraper logic,
# clear previous crawl output before rebuilding.
rm -f data/raw/*.html data/processed/*.json data/chunks/chunks.jsonl

python scripts/01_scrape.py
python scripts/02_process.py
python scripts/03_index.py

streamlit run app/streamlit_app.py
```

## Chat UI behavior

- While an answer is generating, the chat input and suggested-question buttons are disabled, and a spinner shows on the assistant message.
- **Layered funnel** (`src/chain.py`): normalize → **policy** gate (`src/policy.py`, obvious prompt-injection / oversized abuse) → standalone **farewell** → **greeting** → insult-only **frustration** ack → **off-topic** guard (`src/intent_guard.py`) → **vague follow-up** clarification (thread-aware) → **retrieve** (optional query expansion from last assistant turn) → optional **low-confidence ask-first** (no generation, only KB-grounded follow-up chips) → optional **`INTENT_USE_LLM`** JSON router (`src/intent_router.py`: greeting / farewell / frustration / clarify / support + one query rewrite + second retrieve) → **RAG generate** with citations → refusal / human escalation handling.
- Off-topic questions (weather, sports scores, unrelated trivia) get a short refusal without calling retrieval or generation (heuristic rules; optional `OFF_TOPIC_USE_LLM=true` for an extra Ollama check).
- When retrieval confidence is low, the UI may suggest follow-up questions you can click to refine your query.
- Short greetings (`hi`, `hello`, thanks) get a friendly reply without running the knowledge-base search. Standalone goodbyes use `FAREWELL_MESSAGE`.
- Vague follow-ups after an answer (for example “I tried it all but still have issues”) use recent chat context to ask what went wrong instead of guessing new articles—override the greeting text with `GREETING_MESSAGE` in `.env` if you want.
- Set `LOW_CONFIDENCE_ASK_FIRST=true` to skip LLM synthesis when scores are weak but some articles matched: the bot asks structured, title-based follow-ups only. Set `LOW_CONF_HANDOFF_TRAILING_COUNT` (e.g. `2`) to offer human contact after repeated low-confidence turns (requires `low_confidence` stored on prior assistant messages from the UI).
- Theme uses No-IP–style green and light surfaces in Streamlit. Replace CSS variables in `app/streamlit_app.py` with exact hex from [No-IP brand assets](https://www.noip.com/press) if you need a perfect match.

## Local-first defaults

- Embeddings use `sentence-transformers/all-MiniLM-L6-v2` locally by default.
- Generation uses Ollama (`llama3.2:3b`) by default.
- No paid API key is required for the default setup.

## Evaluation

```bash
python eval/evaluate.py
```

Outputs are saved in `eval/results/`.
