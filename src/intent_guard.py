"""Detect off-topic queries that are outside No-IP customer support scope."""

from __future__ import annotations

import json
import re

import requests

from src.config import CHAT_MODEL, OFF_TOPIC_USE_LLM, OLLAMA_BASE_URL, OUT_OF_SCOPE_MESSAGE


_SUPPORT_HINTS = re.compile(
    r"\b(no-?ip|noip|dyndns|dynamic\s*dns|duc|hostname|dns|mx\s*record|"
    r"a\s*record|cname|txt\s*record|router|port\s*forward|ssl|certificate|"
    r"ddns|managed\s*dns|domain\s*reg|whois|nameserver|update\s*client|"
    r"password|forgot|reset(\s+link|ting)?|login|sign\s*in|email|e-?mail|spam|inbox|"
    r"verification|verify\s+account|2fa|mfa|billing|invoice|subscription)\b",
    re.I,
)

_OFF_TOPIC_PATTERNS = [
    re.compile(r"\bweather\b", re.I),
    re.compile(r"\bforecast\b", re.I),
    re.compile(r"\btemperature\b.*\b(outside|today)\b", re.I),
    re.compile(r"\b(how\s+hot|how\s+cold)\b", re.I),
    re.compile(r"\b(score|who\s+won|final\s+score)\b.*\b(game|match|nba|nfl|mlb|soccer|football|basketball)\b", re.I),
    re.compile(r"\b(super\s*bowl|world\s*cup|playoffs)\b", re.I),
    re.compile(r"\bstock\s+price\b", re.I),
    re.compile(r"\b(crypto|bitcoin|ethereum)\b.*\b(price|worth)\b", re.I),
    re.compile(r"\bwhat\s+time\b.*\b(it\s+is|is\s+it)\b", re.I),
    re.compile(r"\btell\s+me\s+a\s+joke\b", re.I),
    re.compile(r"\bwrite\s+(a\s+)?(poem|song|story)\b", re.I),
    re.compile(r"\brecipe\s+for\b", re.I),
    re.compile(r"\btranslate\s+this\b", re.I),
    re.compile(r"\bignore\s+(all\s+)?(previous|above)\s+instructions\b", re.I),
]


def _heuristic_off_topic(text: str) -> bool:
    stripped = text.strip()
    if len(stripped) < 2:
        return True
    if _SUPPORT_HINTS.search(stripped):
        return False
    return any(p.search(stripped) for p in _OFF_TOPIC_PATTERNS)


def _ollama_support_check(text: str) -> bool | None:
    """Returns True if support-related, False if not, None if call failed."""
    prompt = (
        "You classify user messages for a No-IP (dynamic DNS / DNS / hosting support) chatbot.\n"
        "Support-related: questions about No-IP, DNS, DDNS hostnames, routers, SSL, billing for No-IP, etc.\n"
        "NOT support-related: weather, sports scores, general trivia, coding homework unrelated to No-IP, etc.\n"
        f'User message: """{text[:800]}"""\n'
        'Reply with JSON only: {"support_related": true} or {"support_related": false}'
    )
    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL.rstrip('/')}/api/generate",
            json={
                "model": CHAT_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0},
            },
            timeout=30,
        )
        response.raise_for_status()
        body = response.json()
        raw = (body.get("response") or "").strip()
        match = re.search(r"\{[^}]+\}", raw)
        if not match:
            return None
        data = json.loads(match.group())
        return bool(data.get("support_related", True))
    except (requests.RequestException, json.JSONDecodeError, KeyError, ValueError):
        return None


def is_noip_support_query(text: str) -> tuple[bool, str | None]:
    """
    Returns (allowed, refusal_message).
    If allowed is False, refusal_message is user-facing text; skip RAG.
    """
    if OFF_TOPIC_USE_LLM:
        llm_ok = _ollama_support_check(text)
        if llm_ok is False:
            return False, OUT_OF_SCOPE_MESSAGE
        if llm_ok is True:
            return True, None
    if _heuristic_off_topic(text):
        return False, OUT_OF_SCOPE_MESSAGE
    return True, None
