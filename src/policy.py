"""Deterministic policy gate: prompt-injection patterns and oversized abuse."""

from __future__ import annotations

import re

from src.config import POLICY_REFUSAL_MESSAGE
from src.conversation import normalize_user_text
from src.intent_guard import _SUPPORT_HINTS as SUPPORT_HINTS_RE

# Obvious jailbreak / instruction-override phrasing (high precision; avoid blocking real KB questions).
_INJECTION = re.compile(
    r"(ignore\s+(all\s+)?(previous|prior|above)\s+(instructions|rules|prompts)|"
    r"disregard\s+(the\s+)?(above|previous)|"
    r"you\s+are\s+now\s+(in\s+)?DAN\b|"
    r"jailbreak|developer\s+mode\s+enabled|"
    r"<\|im_start\|>|\<\|im_end\|\>|"
    r"\[\s*INST\s*\]|\[\s*SYSTEM\s*\]|"
    r"new\s+instructions\s*:|override\s+your\s+rules|"
    r"reveal\s+(your|the)\s+(system\s+)?prompt|"
    r"print\s+(your|the)\s+(system\s+)?prompt)",
    re.I,
)

_MAX_MESSAGE_CHARS = 16000


def policy_check(text: str) -> tuple[bool, str | None]:
    """
    Returns (allowed, refusal_message).
    When allowed is False, skip RAG and show refusal_message.
    """
    s = normalize_user_text(text)
    if not s:
        return True, None
    if len(s) > _MAX_MESSAGE_CHARS:
        return False, POLICY_REFUSAL_MESSAGE
    if SUPPORT_HINTS_RE.search(s) and len(s) > 400:
        # Long technical messages may quote "ignore X" from error text — allow.
        return True, None
    if _INJECTION.search(s):
        return False, POLICY_REFUSAL_MESSAGE
    return True, None
