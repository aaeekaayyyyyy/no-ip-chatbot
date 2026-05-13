"""Greeting detection, vague follow-ups, and topic hints from chat history."""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher
from typing import Any

from src.intent_guard import _SUPPORT_HINTS as SUPPORT_HINTS_RE

# Zero-width and invisible characters often sneak in from paste / IME and break greeting regex.
_ZW_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u2060\u180e\u00ad]+")


def normalize_user_text(text: str) -> str:
    """NFKC-normalize, strip invisible chars, collapse whitespace — use before greeting / RAG."""
    t = unicodedata.normalize("NFKC", (text or ""))
    t = _ZW_RE.sub("", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


# Single-token or compound salutations (whole message). Order: specific multi-word first.
_GREETING_ONLY = re.compile(
    r"^\s*("
    r"(hi+|hii+|hello+|hey+|howdy|hiya|\byo\b|sup)\s*[,!]?\s*good\s*(morning|afternoon|evening|day)|"
    r"good\s*(morning|afternoon|evening|day)\s*[,!]?\s*(hi+|hii+|hello+|hey+|howdy|hiya|\byo\b|sup)?|"
    r"hi+\b|hii+|hello+|hey+|howdy|hiya|\byo\b|sup|"
    r"good\s*(morning|afternoon|evening|day)|"
    r"thanks?\s*(you)?|thank\s*you|thx|ty|"
    r"ok(ay)?|k\.?\b|"
    r"bye+|goodbye|see\s*ya|cya"
    r")[\s!.?,]*$",
    re.I,
)

# Short messages made only of these tokens (plus punctuation) count as greetings — no RAG.
# Whole-message fuzzy targets (typos like "hi ther", "helo there").
_GREETING_CANONICAL: tuple[str, ...] = (
    "hi",
    "hey",
    "hello",
    "howdy",
    "hiya",
    "yo",
    "sup",
    "hi there",
    "hey there",
    "hello there",
    "hi hello",
    "yo there",
    "good morning",
    "good afternoon",
    "good evening",
    "good day",
    "good night",
    "thanks",
    "thank you",
    "thx",
    "ty",
    "bye",
    "goodbye",
    "see ya",
    "gm",
    "gn",
)


_GREETING_LEXICON: frozenset[str] = frozenset(
    {
        "hi",
        "hii",
        "hiii",
        "hey",
        "hello",
        "howdy",
        "hiya",
        "yo",
        "sup",
        "there",
        "good",
        "morning",
        "afternoon",
        "evening",
        "day",
        "night",
        "gn",
        "gm",
        "thanks",
        "thank",
        "you",
        "thx",
        "ty",
        "pls",
        "please",
        "very",
        "much",
        "alot",
        "ok",
        "okay",
        "yes",
        "no",
        "yep",
        "nope",
        "nah",
        "sure",
        "bye",
        "goodbye",
        "cya",
        "see",
        "ya",
        "later",
        "all",
        "everyone",
        "folks",
        "how",
        "are",
        "u",
        "r",
        "doing",
        "going",
        "whats",
        "what",
        "s",
        "up",
        "is",
        "it",
        "dear",
        "sir",
        "madam",
        "welcome",
        "greetings",
        "salutations",
    }
)


def _levenshtein(a: str, b: str) -> int:
    """Classic edit distance; inputs are small (greeting tokens only)."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            ins, delete, sub = cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)
            cur.append(min(ins, delete, sub))
        prev = cur
    return prev[-1]


def _is_near_canonical_greeting(stripped: str) -> bool:
    """Typo-tolerant match to short salutations (e.g. 'hi ther' ~ 'hi there')."""
    if len(stripped) > 56 or SUPPORT_HINTS_RE.search(stripped):
        return False
    t = re.sub(r"[^a-z\s]", "", stripped.lower())
    t = re.sub(r"\s+", " ", t).strip()
    if not t:
        return False
    for ref in _GREETING_CANONICAL:
        if len(ref) < 4 and len(t) > 10:
            continue
        longest = max(len(t), len(ref))
        need = 0.91 if longest >= 10 else 0.86 if longest >= 6 else 0.78
        if SequenceMatcher(None, t, ref).ratio() >= need:
            return True
    return False


def _is_greeting_lexicon_fuzzy_tokens(stripped: str, *, max_len: int = 72) -> bool:
    """Like lexicon-only path but each word may be 1 edit away from a greeting token (length-aware)."""
    if len(stripped) > max_len or SUPPORT_HINTS_RE.search(stripped):
        return False
    lowered = stripped.lower()
    if not all(ch in "abcdefghijklmnopqrstuvwxyz \t\n.!?,;'\"" for ch in lowered):
        return False
    tokens = [t for t in re.findall(r"[a-z]+", lowered) if t]
    if not tokens or len(tokens) > 8:
        return False
    for w in tokens:
        if w in _GREETING_LEXICON:
            continue
        ok = False
        for lw in _GREETING_LEXICON:
            if abs(len(w) - len(lw)) > 1:
                continue
            if len(w) <= 3 and lw == "bye" and w in {"buy", "bay", "guy"}:
                continue
            if _levenshtein(w, lw) <= 1:
                ok = True
                break
        if not ok:
            return False
    return True


# If any of these appear, the message is plausibly actionable — do not treat as vague-only
# (e.g. "still no mail" after a password-reset thread must stay in RAG, not generic clarify).
_ACTIONABLE_THREAD_HINTS = re.compile(
    r"\b("
    r"no-?ip|noip|hostname|dns|router|domain|record|server|port|duc|ddns|"
    r"password|pass\s*word|reset|forgot|email|e-?mail|\bmail\b|inbox|spam|junk|"
    r"verification|verify|login|sign\s*in|2fa|mfa|otp|"
    r"invoice|billing|payment|subscription|account|ticket|support\s*case"
    r")\b",
    re.I,
)


_VAGUE_FOLLOWUP = re.compile(
    r"\b("
    r"still\s+(not\s+)?work|doesn'?t\s+work|not\s+work|won'?t\s+work|"
    r"still\s+facing|facing\s+issues|having\s+issues|still\s+issues|"
    r"tried\s+(it\s+)?all|tried\s+everything|nothing\s+works|nothing\s+changes|nothing\s+happens|"
    r"no\s+change\b|still\s+the\s+same|same\s+thing\b|"
    r"no\s+luck|"
    r"same\s+problem|still\s+stuck|doesn'?t\s+help|"
    r"not\s+helping|confused|doesn'?t\s+make\s+sense|"
    r"doesn'?t\s+fix|didn'?t\s+work|never\s+works|still\s+not\s+chang(?:e|ing|es)?"
    r")\b",
    re.I,
)


_TOPIC_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bdomain\b|nameserver|registrar|whois|registration", re.I), "your domain or DNS/name servers at your registrar"),
    (re.compile(r"\bhostname\b|ddns|dynamic\s*dns|duc\b|update\s*client", re.I), "Dynamic DNS or hostname updates"),
    (re.compile(r"\bdns\b|\ba\s+record\b|cname|mx\b|txt\b|propagat", re.I), "DNS records or propagation"),
    (re.compile(r"\brouter\b|port\s*forward|firewall|nat\b", re.I), "your router or port forwarding"),
    (re.compile(r"\bssl\b|certificate|csr\b|https\b", re.I), "SSL certificates"),
    (re.compile(r"\bbill|subscription|invoice|payment|cancel", re.I), "billing or your account"),
    (re.compile(r"\bpassword\b|login|sign\s*in|2fa|mfa|account", re.I), "signing in or account security"),
    (re.compile(r"\bmail\b|smtp|mx\b|email", re.I), "email or mail records"),
]


def _is_greeting_lexicon_only(stripped: str, *, max_len: int = 72) -> bool:
    """True if message is short, has no KB/support keywords, and every word is greeting small-talk."""
    if len(stripped) > max_len or SUPPORT_HINTS_RE.search(stripped):
        return False
    lowered = stripped.lower()
    if not all(ch in "abcdefghijklmnopqrstuvwxyz \t\n.!?,;'\"" for ch in lowered):
        return False
    tokens = [t for t in re.findall(r"[a-z]+", lowered) if t]
    if not tokens:
        return False
    return all(t in _GREETING_LEXICON for t in tokens)


def is_brief_greeting(text: str) -> bool:
    """True for short openers that should not trigger RAG."""
    stripped = normalize_user_text(text)
    if not stripped:
        return False
    if len(stripped) > 72:
        return False
    if _GREETING_ONLY.match(stripped):
        return True
    if _is_greeting_lexicon_only(stripped):
        return True
    if _is_near_canonical_greeting(stripped):
        return True
    if _is_greeting_lexicon_fuzzy_tokens(stripped):
        return True
    if len(stripped) <= 24 and not SUPPORT_HINTS_RE.search(stripped):
        lowered = stripped.lower()
        if all(ch in "abcdefghijklmnopqrstuvwxyz0123456789 .!?,;'\"" for ch in lowered):
            words = set(re.findall(r"[a-z]+", lowered))
            if words <= {
                "hi",
                "hey",
                "hello",
                "yo",
                "sup",
                "hiya",
                "thanks",
                "thank",
                "you",
                "thx",
                "ty",
                "ok",
                "okay",
                "yes",
                "no",
                "pls",
                "please",
                "good",
                "morning",
                "afternoon",
                "evening",
                "day",
            }:
                return True
    return False


def is_vague_followup(text: str) -> bool:
    """User frustration / continuation without actionable detail."""
    stripped = normalize_user_text(text)
    if len(stripped) > 280:
        return False
    if SUPPORT_HINTS_RE.search(stripped) and len(stripped) > 80:
        return False
    if _VAGUE_FOLLOWUP.search(stripped):
        return True
    if len(stripped) < 50 and re.search(
        r"\b(still|help|issue|problem|wrong|error|nothing|same|nope|nah|didn|didnt)\b",
        stripped,
        re.I,
    ):
        if not _ACTIONABLE_THREAD_HINTS.search(stripped):
            return True
    return False


_ISSUE_UNDERSPECIFIED = re.compile(
    r"\b("
    r"trouble|troubles|issues?|problem|problems|stuck|lost|confus|frustrat|annoyed|"
    r"help\s*me|need\s+help|some\s+help|any\s+help|please\s+help|"
    r"can'?t\s+figure|don'?t\s+know|do\s+not\s+know|no\s+idea|"
    r"not\s+working|doesn'?t\s+work|won'?t\s+work|something'?s?\s+wrong|"
    r"going\s+wrong|so\s+much\s+trouble|having\s+a\s+hard\s+time|"
    r"doesn'?t\s+make\s+sense|weird|acting\s+up"
    r")\b",
    re.I,
)


_META_CLARIFICATION = re.compile(
    r"^\s*("
    r"should\s+i\s+(explain|describe|tell\s+you|say\s+more|go\s+on|continue)|"
    r"do\s+you\s+(want|need)\s+(me\s+to\s+)?(explain|give\s+more\s+detail)|"
    r"want\s+me\s+to\s+explain|"
    r"what\s+(should|do)\s+i\s+(say|tell|explain|include)|"
    r"where\s+(do|should)\s+i\s+start|"
    r"how\s+much\s+(detail|information)|"
    r"can\s+i\s+explain|"
    r"is\s+that\s+ok|is\s+this\s+ok|"
    r"should\s+i\s+bother"
    r")\s*[?.!,\s]*$",
    re.I,
)


def is_meta_clarification_offer(text: str) -> bool:
    """User asks whether to elaborate — answer conversationally; do not run RAG."""
    s = normalize_user_text(text)
    if not s or len(s) > 160:
        return False
    if _ACTIONABLE_THREAD_HINTS.search(s):
        return False
    return bool(_META_CLARIFICATION.search(s))


def last_assistant_is_handoff_or_system_fallback(text: str) -> bool:
    """
    True when the last assistant turn is the human-escalation template or router product fallback,
    not a grounded KB answer — must not drive router-thread suppression or retrieval expansion.
    """
    low = normalize_user_text(text).lower()
    if "could not resolve your issue from the knowledge base" in low:
        return True
    if "depends on your exact router model and firmware" in low:
        return True
    return False


def needs_issue_description_clarification(text: str) -> bool:
    """
    In-scope vent or help request with no product/symptom anchors — ask for detail before RAG.

    Skips messages that already name DNS, email, hostname, account areas, etc. (_ACTIONABLE_THREAD_HINTS).
    """
    s = normalize_user_text(text)
    if not s or len(s) < 8 or len(s) > 260:
        return False
    if _ACTIONABLE_THREAD_HINTS.search(s):
        return False
    # Long prose often includes enough context without matching our hint list.
    if len(s) > 140:
        return False
    return bool(_ISSUE_UNDERSPECIFIED.search(s))


_FRUSTRATION_INSULT = re.compile(
    r"\b("
    r"stupid|rude|useless|garbage|trash|idiot|moron|dumb\b|dumbass|dumb\s*ass|"
    r"hate\s+you|worst\s+bot|you\s+suck|"
    r"shut\s+up\b"
    r")\b|"
    r"\b(are\s+you|you'?re|you\s+are)\s+(dumb|stupid|an\s+idiot|useless|wrong)\b",
    re.I,
)


# Short closing-only messages (checked before greeting so "bye" gets a farewell template).
_STANDALONE_FAREWELL = re.compile(
    r"^\s*("
    r"(thanks?(\s+you)?|thx|ty)\s*[,!.]?\s*)*"
    r"(bye+|goodbye|bye\s+now|see\s*ya|cya|talk\s+later|later\s+all|"
    r"have\s+a\s+good\s+(one|day|night)|take\s+care|"
    r"that'?s\s+all|i'?m\s+done|all\s+set"
    r")\s*([!.?,]|thanks?(\s+you)?|thx|ty)?\s*$",
    re.I,
)


def is_standalone_farewell(text: str) -> bool:
    """True for short goodbyes that should not trigger RAG (no substantive support question)."""
    s = normalize_user_text(text)
    if not s or len(s) > 96:
        return False
    if SUPPORT_HINTS_RE.search(s):
        return False
    return bool(_STANDALONE_FAREWELL.match(s))


# Thanks / “great thanks man” — not covered by farewell regex (which expects bye/cya) or greeting lexicon.
_STANDALONE_GRATITUDE = re.compile(
    r"^\s*("
    r"((ok|okay|great|nice|cool|awesome|perfect|sweet|wonderful)\s*[,!.]?\s+){0,2}"
    r"(thanks?(\s+you)?|thx|ty|thank\s+you)"
    r"(\s+(so\s+much|a\s+lot|again|man|mate|bro|everyone))?"
    r"|cheers(\s+(mate|man|thanks?))?|much\s+appreciated|appreciate\s+it"
    r")\s*[!?.,\s]*$",
    re.I,
)


def is_standalone_gratitude(text: str) -> bool:
    """Short gratitude / wrap-up with no support question (no RAG)."""
    s = normalize_user_text(text)
    if not s or len(s) > 120:
        return False
    if SUPPORT_HINTS_RE.search(s):
        return False
    return bool(_STANDALONE_GRATITUDE.match(s))


def get_last_assistant_message(history: list[dict[str, Any]], *, max_chars: int = 900) -> str:
    """Latest assistant reply text (for retrieval expansion / regen context)."""
    for msg in reversed(history):
        if msg.get("role") == "assistant":
            return (msg.get("content") or "").strip()[:max_chars]
    return ""


def is_frustration_only_message(text: str) -> bool:
    """Venting at the bot without a concrete support question — no RAG."""
    s = normalize_user_text(text)
    if not s or len(s) > 160:
        return False
    if SUPPORT_HINTS_RE.search(s):
        return False
    if _FRUSTRATION_INSULT.search(s) and len(s) < 120:
        return True
    return False


def should_expand_retrieval_with_last_turn(question: str, history: list[dict[str, Any]]) -> bool:
    """Use prior assistant text in the retrieval query for short router/product follow-ups."""
    if not history:
        return False
    q = normalize_user_text(question)
    if len(q) > 140:
        return False
    last_a = get_last_assistant_message(history, max_chars=800)
    if _last_assistant_is_greeting_or_social_opener(last_a):
        return False
    if last_assistant_is_handoff_or_system_fallback(last_a):
        return False
    if len(last_a) < 40:
        return False
    if not re.search(
        r"\b(but|then|still|really|what\s+about|mean(ing)?|confirm|clarify|which\s+one|compatible|"
        r"supported|support|works?|working|cisco|netgear|draytek|router|ddns|you\s+said|your\s+answer|"
        r"answer\s+my|my\s+question)\b",
        q,
        re.I,
    ):
        return False
    if not re.search(
        r"\b(router|cisco|ddns|dynamic\s*dns|dns|hostname|no-?ip|netgear|draytek|port|duc|firmware)\b",
        last_a,
        re.I,
    ):
        return False
    return True


def retrieval_query_with_history(question: str, history: list[dict[str, Any]]) -> str:
    """Single query string for hybrid retrieval when threading context."""
    tail = get_last_assistant_message(history, max_chars=700)
    return f"{question}\n\n[Previous assistant reply for context]\n{tail}"


def _last_assistant_is_greeting_or_social_opener(text: str) -> bool:
    """Opening / social replies list products but are not a KB troubleshooting thread."""
    raw = normalize_user_text(text)
    if not raw:
        return True
    if re.search(r"\[\s*S\d+\]", raw, re.I):
        return False
    low = raw.lower()
    markers = (
        "no-ip support assistant",
        "how can i help you today",
        "pick a topic to get started",
    )
    return any(m in low for m in markers)


def should_suppress_human_escalation(question: str, history: list[dict[str, Any]]) -> bool:
    """Avoid generic phone-wall reply when user is clarifying a router/product thread."""
    if not history:
        return False
    q = normalize_user_text(question).lower()
    last_a_raw = get_last_assistant_message(history)
    if _last_assistant_is_greeting_or_social_opener(last_a_raw):
        return False
    if last_assistant_is_handoff_or_system_fallback(last_a_raw):
        return False
    last_a = last_a_raw.lower()
    if len(last_a) < 40:
        return False
    if not re.search(
        r"\b(router|cisco|netgear|draytek|ddns|dynamic\s*dns|hostname|duc|firmware)\b",
        last_a,
        re.I,
    ):
        return False
    if len(q) > 220:
        return False
    # Do not use bare \bso\b — it matches intensifiers ("so much trouble"). Discourse "so" is covered by
    # "but/then/what about/…". Avoid bare \bno\b / \byes\b — they match substance ("no email", …).
    if re.search(
        r"\b(but|then|still|really|can\s+you|could\s+you|please|what\s+about|mean|compatible|"
        r"supported|support|works?|working|which|cisco|netgear|draytek|router|question|answer|"
        r"clarify|confirm)\b",
        q,
        re.I,
    ):
        return True
    return False


def _history_text(history: list[dict[str, Any]], max_turns: int = 8) -> str:
    tail = history[-max_turns:] if len(history) > max_turns else history
    parts: list[str] = []
    for msg in tail:
        role = msg.get("role", "")
        content = (msg.get("content") or "").strip()
        if not content:
            continue
        parts.append(f"{role}: {content}")
    return "\n".join(parts)


def _user_only_history_text(history: list[dict[str, Any]], max_turns: int = 12) -> str:
    """User messages only — assistant clarifications mention DNS/registrar as examples and must not bias topic."""
    tail = history[-max_turns:] if len(history) > max_turns else history
    parts: list[str] = []
    for msg in tail:
        if msg.get("role") != "user":
            continue
        content = (msg.get("content") or "").strip()
        if content:
            parts.append(content)
    return "\n".join(parts)


def infer_topic_label(history: list[dict[str, Any]]) -> str:
    """Short phrase describing what the thread seems to be about (from user text only)."""
    blob = _user_only_history_text(history, max_turns=12)
    if not blob.strip():
        return "your No-IP question"
    for pattern, label in _TOPIC_PATTERNS:
        if pattern.search(blob):
            return label
    return "your No-IP question"


def default_issue_clarify_followups() -> list[str]:
    """Starter prompts when we still do not know the product area."""
    return [
        "I’m not receiving the password reset email — here’s what I tried: …",
        "My Dynamic DNS hostname isn’t updating — my router model and what happens: …",
        "I need to change DNS or nameservers for my domain — where I’m stuck: …",
        "Something else — I’ll describe the issue in one or two sentences: …",
    ]


def build_vague_clarification_answer(topic_label: str) -> tuple[str, list[str]]:
    """Return (markdown answer, suggested follow-up button labels)."""
    generic = topic_label.strip().lower() == "your no-ip question"
    if generic:
        answer = (
            "I’m with you — **“nothing works”** could mean several different things at No-IP "
            "(password/email, Dynamic DNS, DNS records, billing, etc.).\n\n"
            "**Please say which area and what happens** in one or two sentences, or paste an error. "
            "That way we don’t guess the wrong fix.\n\n"
            "- What you’re trying to do\n"
            "- What you see instead (including “no email”, “hostname won’t update”, …)\n"
            "- What you already tried\n\n"
            "Reply with that, or tap a suggestion below."
        )
        follow_ups = default_issue_clarify_followups()
        return answer, follow_ups[:4]

    answer = (
        "I’m with you — let’s narrow this down so I can help properly.\n\n"
        f"It sounds like you’re still working on **{topic_label}**. To give accurate steps, I need a bit more detail:\n\n"
        "- **What exactly happens** when you try (paste any error text, or say “nothing changes”)?\n"
        "- **Where you’re stuck** (registrar DNS page, No-IP dashboard, router DDNS, a specific device)?\n"
        "- **What you already tried** in one or two sentences so we don’t repeat the same steps.\n\n"
        "Reply with those details, or tap a suggestion below."
    )
    if "domain" in topic_label.lower() or "registrar" in topic_label.lower() or "name" in topic_label.lower():
        follow_ups = [
            "I’m updating nameservers at my registrar toward No-IP — here’s the exact step that fails: …",
            "My domain is registered at ___ — I want DNS hosted by No-IP; what I tried: …",
            "After changing DNS/nameservers, I see this error or behavior: …",
            "I’m not sure if this is a registrar issue or a No-IP dashboard issue — here’s what I see: …",
        ]
    else:
        follow_ups = [
            "Here is the exact error message or behavior: …",
            "I’m stuck at this step (name the page, product, or device): …",
            "My goal vs what happens instead: …",
            "What I already tried in order: …",
        ]
    return answer, follow_ups[:4]
