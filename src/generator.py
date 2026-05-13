"""Grounded response generation from retrieved support context."""

from __future__ import annotations

from typing import Any

import requests
import unicodedata
from openai import OpenAI

from src.config import (
    ANTHROPIC_API_KEY,
    CHAT_MODEL,
    DEFAULT_FALLBACK_MESSAGE,
    LLM_PROVIDER,
    OLLAMA_BASE_URL,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
)
from src.conversation import normalize_user_text


def _answer_match_lower(text: str) -> str:
    """Lowercase answer text with Unicode apostrophes normalized for substring checks."""
    t = normalize_user_text(text)
    for u in ("\u2019", "\u2018", "\u2032", "\u0060"):
        t = t.replace(u, "'")
    return unicodedata.normalize("NFKC", t).lower()


SYSTEM_PROMPT = """You are No-IP's AI support assistant.

Rules:
1) Answer using only the provided support context snippets.
2) Do not invent product details, plans, features, or troubleshooting steps.
3) Do not claim the user is “following up on a previous message” or ask for “previous conversation” details unless a **Recent assistant message** block is included below — if there is none, answer the question as stated.
4) If the user is following up on your previous reply, reconcile with the snippets: do not contradict a correct prior answer; if snippets are unclear, say what is unclear (e.g. exact router model) instead of refusing outright.
5) If context is insufficient, say exactly: "I don't have enough verified support context to answer that from our articles." Then add one short sentence: contact No-IP support at https://www.noip.com/contact or open a ticket at https://www.noip.com/ticket — do not invent phone numbers.
6) For **password reset, login, or “not receiving email”** questions: if snippets describe reset links, spam/junk folders, or account email verification, answer with those steps and [S#] citations. Refuse only when snippets contain no relevant password/email guidance.
7) Keep answers concise and actionable.
8) When you do answer from snippets, cite sources with [S#] tags tied to provided context. If you cannot answer from snippets, do not fabricate [S#] citations.
"""


def looks_like_refusal_answer(text: str) -> bool:
    """True when the model declines to help (generic refusal), so we should not show KB sources."""
    raw = (text or "").strip()
    if not raw or len(raw) > 600:
        return False
    t = _answer_match_lower(raw)
    needles = (
        "can't assist",
        "cannot assist",
        "can not assist",
        "unable to assist",
        "unable to help",
        "i'm not able to help",
        "i am not able to help",
        "not able to assist",
        "cannot comply",
        "can't comply",
        "shouldn't assist",
        "should not assist",
        "i can't help with that",
        "i cannot help with that",
        "can't help with that",
        "cannot help with that",
    )
    if any(n in t for n in needles):
        return True
    if "sorry" in t and ("can't" in t or "cannot" in t) and ("assist" in t or "comply" in t):
        return True
    if "verified support context" in t and (
        "don't have enough" in t
        or "do not have enough" in t
        or "sorry" in t
        or "unable to" in t
        or "can't provide" in t
        or "cannot provide" in t
    ):
        return True
    return False


def _build_context(chunks: list[dict]) -> str:
    lines: list[str] = []
    for i, chunk in enumerate(chunks, start=1):
        md = chunk.get("metadata", {})
        lines.append(
            f"[S{i}] Title: {md.get('title', '')}\n"
            f"Category: {md.get('category', '')}\n"
            f"URL: {md.get('source_url', '')}\n"
            f"Content: {chunk.get('text', '')}"
        )
    return "\n\n".join(lines)


def _openai_client() -> OpenAI:
    kwargs: dict[str, Any] = {"api_key": OPENAI_API_KEY}
    if OPENAI_BASE_URL:
        kwargs["base_url"] = OPENAI_BASE_URL
    return OpenAI(**kwargs)


def _generate_openai(user_prompt: str) -> str:
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is required for OpenAI generation.")
    client = _openai_client()
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0.1,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    return response.choices[0].message.content or DEFAULT_FALLBACK_MESSAGE


def _generate_anthropic(user_prompt: str) -> str:
    from anthropic import Anthropic

    if not ANTHROPIC_API_KEY:
        raise ValueError("ANTHROPIC_API_KEY is required for Anthropic generation.")
    client = Anthropic(api_key=ANTHROPIC_API_KEY)
    response = client.messages.create(
        model=CHAT_MODEL,
        system=SYSTEM_PROMPT,
        max_tokens=600,
        temperature=0.1,
        messages=[{"role": "user", "content": user_prompt}],
    )
    if not response.content:
        return DEFAULT_FALLBACK_MESSAGE
    return response.content[0].text


def _generate_ollama(user_prompt: str) -> str:
    payload = {
        "model": CHAT_MODEL,
        "prompt": f"{SYSTEM_PROMPT}\n\n{user_prompt}",
        "stream": False,
        "options": {"temperature": 0.1},
    }
    try:
        response = requests.post(f"{OLLAMA_BASE_URL}/api/generate", json=payload, timeout=120)
        response.raise_for_status()
        body = response.json()
    except requests.RequestException as exc:
        raise RuntimeError(
            "Ollama generation failed. Ensure the Ollama app or `ollama serve` is running, "
            f"{OLLAMA_BASE_URL} is reachable, and `ollama pull {CHAT_MODEL}` has been run. "
            f"Underlying error: {exc}"
        ) from exc
    return body.get("response", "").strip() or DEFAULT_FALLBACK_MESSAGE


def generate_answer(
    question: str,
    chunks: list[dict],
    *,
    conversation_tail: str | None = None,
) -> dict:
    """Generate a grounded answer from retrieved chunks.

    Optional conversation_tail: last assistant message when the user is following up,
    so the model can stay consistent with the thread.
    """
    if not chunks:
        return {"answer": DEFAULT_FALLBACK_MESSAGE, "fallback": True}

    context = _build_context(chunks)
    tail_block = ""
    if conversation_tail and conversation_tail.strip():
        tail_block = (
            "\n\nRecent assistant message (user is following up — stay consistent when snippets agree; "
            "if unclear, say what detail is missing, e.g. router model/firmware):\n"
            f"{conversation_tail.strip()[:950]}\n"
        )
    user_prompt = (
        f"Question:\n{question}{tail_block}\n"
        f"Support context snippets:\n{context}\n\n"
        "Write the final response and include [S#] citations for each claim."
    )

    provider = LLM_PROVIDER.lower()
    if provider == "anthropic":
        answer = _generate_anthropic(user_prompt)
    elif provider == "ollama":
        answer = _generate_ollama(user_prompt)
    else:
        answer = _generate_openai(user_prompt)

    lowered = _answer_match_lower(answer)
    # If the model hedges about verified context, chain hides irrelevant Sources and shows official contacts.
    _insufficient_phrases = (
        "do not have enough verified support context",
        "don't have enough verified support context",
        "dont have enough verified support context",
        "i don't have enough verified support context",
        "do not have enough verified support",
        "don't have enough verified support",
        "don't have enough verified support to",
        "not enough verified support context",
        "lack enough verified support context",
        "insufficient verified support context",
        "enough verified support context to provide",
        "enough verified support context to answer",
    )
    fallback = any(p in lowered for p in _insufficient_phrases)
    return {"answer": answer.strip(), "fallback": fallback}
