"""Optional Ollama JSON intent routing when retrieval confidence is low or empty."""

from __future__ import annotations

import json
import re
from typing import Any

import requests

from src.config import INTENT_MODEL, OLLAMA_BASE_URL

_INTENTS = frozenset(
    {
        "greeting",
        "farewell",
        "frustration",
        "vague_clarification",
        "support_question",
    }
)


def _ollama_json(prompt: str) -> dict[str, Any] | None:
    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL.rstrip('/')}/api/generate",
            json={
                "model": INTENT_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0},
            },
            timeout=45,
        )
        response.raise_for_status()
        body = response.json()
        raw = (body.get("response") or "").strip()
        match = re.search(r"\{[\s\S]*\}", raw)
        if not match:
            return None
        return json.loads(match.group())
    except (requests.RequestException, json.JSONDecodeError, TypeError, ValueError):
        return None


def _normalize_s(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _filter_follow_ups(suggestions: Any, titles: list[str]) -> list[str]:
    """Keep only suggestions clearly tied to KB titles (substring match either way)."""
    if not isinstance(suggestions, list):
        return []
    titles_n = [_normalize_s(t) for t in titles if t and len(t.strip()) > 6]
    out: list[str] = []
    seen: set[str] = set()
    for item in suggestions[:6]:
        if not isinstance(item, str):
            continue
        s = item.strip()
        if not s or len(s) > 220:
            continue
        sn = _normalize_s(s)
        ok = False
        for tn in titles_n:
            if len(tn) < 8:
                continue
            if tn in sn or sn in tn:
                ok = True
                break
        if ok and sn not in seen:
            seen.add(sn)
            out.append(s)
    return out[:4]


def classify_low_confidence_intent(
    question: str,
    *,
    last_assistant: str,
    chunk_titles: list[str],
) -> dict[str, Any] | None:
    """
    Ask the LLM to classify the user message when retrieval is weak.

    Returns dict with keys: intent, follow_up_suggestions (list), query_rewrite (str | None).
    Returns None if the call fails or JSON is invalid.
    """
    titles_block = "\n".join(f"- {t}" for t in chunk_titles[:8] if t)
    if not titles_block:
        titles_block = "(no article titles retrieved)"

    prompt = (
        "You route messages for a No-IP (Dynamic DNS / DNS support) chatbot.\n"
        "The knowledge-base search was WEAK or EMPTY, so classify the user's LATEST message.\n"
        "Choose exactly one intent:\n"
        "- greeting: hello, hi, good morning, casual openers\n"
        "- farewell: goodbye, bye, thanks bye, talk later\n"
        "- frustration: insults the bot or angry venting WITHOUT a concrete No-IP technical question\n"
        "- vague_clarification: user needs help but gave no hostname, device, error, or clear step\n"
        "- support_question: user wants factual No-IP/DNS/router help (even if phrased oddly)\n\n"
        "If intent is vague_clarification, suggest 1-4 short follow-up prompts the USER could send next.\n"
        "Each follow_up MUST closely match one of the article titles listed (same topic wording), "
        "or paraphrase it clearly — do not invent unrelated products.\n"
        "If intent is support_question, you may set query_rewrite to a clearer search query string "
        "(No-IP/DNS terms) or null if the original is fine.\n\n"
        f'Latest user message: """{question[:600]}"""\n'
        f'Previous assistant message (may be empty): """{last_assistant[:700]}"""\n'
        f"Retrieved article titles:\n{titles_block}\n\n"
        'Reply with JSON only, shape:\n'
        '{"intent":"greeting|farewell|frustration|vague_clarification|support_question",'
        '"follow_up_suggestions":["..."], "query_rewrite": null or "..."}'
    )

    data = _ollama_json(prompt)
    if not data or not isinstance(data, dict):
        return None
    intent = str(data.get("intent", "")).strip().lower()
    if intent not in _INTENTS:
        return None
    raw_follow = data.get("follow_up_suggestions")
    follow = _filter_follow_ups(raw_follow, chunk_titles)
    rewrite = data.get("query_rewrite")
    if rewrite is not None and not isinstance(rewrite, str):
        rewrite = None
    if isinstance(rewrite, str):
        rewrite = rewrite.strip()[:400] or None
    return {
        "intent": intent,
        "follow_up_suggestions": follow,
        "query_rewrite": rewrite,
    }
