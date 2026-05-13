# Deployment and Operations Guide

## Local setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Fill `.env` with API keys:

- `OPENAI_API_KEY` for embeddings and (optionally) generation.
- `ANTHROPIC_API_KEY` only if `LLM_PROVIDER=anthropic`.

## Build the index

```bash
python scripts/01_scrape.py
python scripts/02_process.py
python scripts/03_index.py
```

## Run the chatbot

```bash
streamlit run app/streamlit_app.py
```

## Run evaluation

```bash
python eval/evaluate.py
```

Results are written to `eval/results/`.

## Streamlit Cloud notes

- Add secrets in app settings (`OPENAI_API_KEY`, optional `ANTHROPIC_API_KEY`).
- Ensure `vectorstore/` is either rebuilt on startup or backed by persistent storage.
- If startup time is constrained, prebuild the vector store and package required artifacts.

## Maintenance workflow

- Refresh knowledge base periodically by rerunning scripts `01 -> 02 -> 03`.
- Track low-confidence and fallback responses in app telemetry.
- Expand benchmark questions in `eval/test_questions.json` as new support themes emerge.
