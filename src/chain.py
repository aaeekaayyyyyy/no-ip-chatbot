"""End-to-end RAG chain: layered funnel (policy → social → scope → RAG → clarify / handoff)."""

from __future__ import annotations

import re
from typing import Any

from src.config import (
    CLARIFY_ISSUE_MESSAGE,
    DEFAULT_FALLBACK_MESSAGE,
    META_ELABORATION_ACK_MESSAGE,
    FAREWELL_MESSAGE,
    THANKS_ACK_MESSAGE,
    FOLLOW_UP_SCORE_THRESHOLD,
    FRUSTRATION_ACK_MESSAGE,
    GREETING_MESSAGE,
    HUMAN_SUPPORT_ESCALATION_MESSAGE,
    INTENT_USE_LLM,
    LOW_CONF_HANDOFF_TRAILING_COUNT,
    LOW_CONFIDENCE_ASK_FIRST,
    LOW_CONFIDENCE_ASK_FIRST_MESSAGE,
    PRODUCT_FOLLOWUP_FALLBACK_MESSAGE,
    RETRIEVAL_SCORE_THRESHOLD,
    USE_HYBRID_RETRIEVAL,
)
from src.conversation import (
    build_vague_clarification_answer,
    default_issue_clarify_followups,
    get_last_assistant_message,
    infer_topic_label,
    is_brief_greeting,
    is_frustration_only_message,
    is_standalone_farewell,
    is_standalone_gratitude,
    is_meta_clarification_offer,
    is_vague_followup,
    last_assistant_is_handoff_or_system_fallback,
    needs_issue_description_clarification,
    normalize_user_text,
    retrieval_query_with_history,
    should_expand_retrieval_with_last_turn,
    should_suppress_human_escalation,
)
from src.generator import generate_answer, looks_like_refusal_answer
from src.intent_guard import is_noip_support_query
from src.intent_router import classify_low_confidence_intent
from src.policy import policy_check
from src.retriever import retrieve

_ACCOUNT_PASSWORD_QUERY = re.compile(
    r"\b("
    r"password|forgot|reset(\s+link|ting)?|login|sign\s*in|"
    r"can'?t\s+log|verification\s+email|email\s+verification|2fa|mfa"
    r")\b",
    re.I,
)


def _trailing_low_confidence_assistants(history: list[dict[str, Any]]) -> int:
    """Count consecutive assistant turns at end of history marked low_confidence (for streak handoff)."""
    n = 0
    for msg in reversed(history):
        if msg.get("role") != "assistant":
            continue
        if msg.get("low_confidence"):
            n += 1
        else:
            break
    return n


def _chunk_titles(chunks: list[dict]) -> list[str]:
    out: list[str] = []
    for c in chunks:
        md = c.get("metadata", {}) or {}
        t = (md.get("title") or "").strip()
        if t:
            out.append(t)
    return out


def _citation_payload(chunks: list[dict]) -> list[dict]:
    citations: list[dict] = []
    for i, chunk in enumerate(chunks, start=1):
        md = chunk.get("metadata", {})
        citations.append(
            {
                "label": f"S{i}",
                "url": md.get("source_url", ""),
                "title": md.get("title", ""),
                "category": md.get("category", ""),
                "score": round(float(chunk.get("score", 0.0)), 4),
            }
        )
    return citations


def _build_follow_up_questions(chunks: list[dict], _question: str) -> list[str]:
    """Template follow-ups when retrieval confidence is low but some context exists."""
    out: list[str] = []
    seen: set[str] = set()

    def add(text: str) -> None:
        text = text.strip()
        if text and text not in seen and len(text) < 220:
            seen.add(text)
            out.append(text)

    add("Which area applies: Dynamic DNS, Managed DNS, domain registration, billing, or routers/firewalls?")
    add("What device or software are you using (router brand, Windows, Mac, Linux, or camera/NVR)?")

    for chunk in chunks[:4]:
        md = chunk.get("metadata", {}) or {}
        title = (md.get("title") or "").strip() or "this article"
        category = (md.get("category") or "").strip()
        cat_part = f' ({category.replace("-", " ")})' if category else ""
        add(f'Is your issue related to "{title}"{cat_part}? Say what you already tried.')

    add("Can you paste any exact error message or hostname (redact passwords)?")
    return out[:5]


def _greeting_follow_ups() -> list[str]:
    return [
        "How do I configure Dynamic DNS on my router?",
        "How do I change DNS or nameservers for my domain?",
        "My hostname is not updating — what should I check?",
        "How do I reset my No-IP account password?",
    ]


def _response(
    *,
    answer: str,
    citations: list[dict] | None = None,
    chunks: list[dict] | None = None,
    confidence: float = 0.0,
    low_confidence: bool = False,
    fallback: bool = False,
    follow_up_questions: list[str] | None = None,
    out_of_scope: bool = False,
    clarification_only: bool = False,
    greeting_only: bool = False,
    farewell_only: bool = False,
    escalate_to_human: bool = False,
    frustration_ack: bool = False,
    policy_blocked: bool = False,
    low_confidence_ask_first: bool = False,
    thanks_ack_only: bool = False,
) -> dict[str, Any]:
    return {
        "answer": answer,
        "citations": citations or [],
        "retrieved_chunks": chunks or [],
        "confidence": confidence,
        "low_confidence": low_confidence,
        "fallback": fallback,
        "follow_up_questions": follow_up_questions or [],
        "out_of_scope": out_of_scope,
        "clarification_only": clarification_only,
        "greeting_only": greeting_only,
        "farewell_only": farewell_only,
        "escalate_to_human": escalate_to_human,
        "frustration_ack": frustration_ack,
        "policy_blocked": policy_blocked,
        "low_confidence_ask_first": low_confidence_ask_first,
        "thanks_ack_only": thanks_ack_only,
    }


def ask(
    question: str,
    category_filter: str | None = None,
    use_hybrid: bool | None = None,
    chat_history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run layered funnel + grounded generation; return UI-ready payload.

    chat_history: prior turns only (exclude the current user message), each dict
    may include role, content, citations, follow_up_questions, low_confidence, etc.
    """
    question = normalize_user_text(question)
    if not question:
        return _response(
            answer="I didn’t catch a question — please type a No-IP support question above.",
            fallback=True,
        )

    prior = list(chat_history or [])
    has_assistant_turn = any(m.get("role") == "assistant" for m in prior)

    ok_policy, policy_refusal = policy_check(question)
    if not ok_policy and policy_refusal:
        return _response(
            answer=policy_refusal,
            fallback=True,
            policy_blocked=True,
        )

    if is_standalone_farewell(question):
        return _response(
            answer=FAREWELL_MESSAGE,
            confidence=1.0,
            farewell_only=True,
        )

    if is_standalone_gratitude(question):
        return _response(
            answer=THANKS_ACK_MESSAGE,
            confidence=1.0,
            thanks_ack_only=True,
        )

    if is_brief_greeting(question):
        return _response(
            answer=GREETING_MESSAGE,
            confidence=1.0,
            follow_up_questions=_greeting_follow_ups(),
            greeting_only=True,
        )

    if is_frustration_only_message(question):
        return _response(
            answer=FRUSTRATION_ACK_MESSAGE,
            frustration_ack=True,
        )

    allowed, refusal = is_noip_support_query(question)
    if not allowed and refusal:
        return _response(
            answer=refusal,
            fallback=True,
            out_of_scope=True,
        )

    if is_vague_followup(question) and has_assistant_turn and len(prior) >= 1:
        topic = infer_topic_label(prior)
        clarify_answer, clarify_followups = build_vague_clarification_answer(topic)
        return _response(
            answer=clarify_answer,
            follow_up_questions=clarify_followups,
            clarification_only=True,
        )

    if needs_issue_description_clarification(question):
        return _response(
            answer=CLARIFY_ISSUE_MESSAGE,
            follow_up_questions=default_issue_clarify_followups(),
            clarification_only=True,
        )

    if is_meta_clarification_offer(question):
        return _response(
            answer=META_ELABORATION_ACK_MESSAGE,
            follow_up_questions=default_issue_clarify_followups(),
            clarification_only=True,
        )

    retrieval_mode = USE_HYBRID_RETRIEVAL if use_hybrid is None else use_hybrid
    q_retrieve = question
    if prior and should_expand_retrieval_with_last_turn(question, prior):
        q_retrieve = retrieval_query_with_history(question, prior)

    chunks = retrieve(q_retrieve, use_hybrid=retrieval_mode, category_filter=category_filter)
    citations = _citation_payload(chunks)
    top_score = max((float(c.get("score", 0.0)) for c in chunks), default=0.0)
    low_confidence = top_score < RETRIEVAL_SCORE_THRESHOLD
    follow_up_questions: list[str] = []
    if chunks and top_score < FOLLOW_UP_SCORE_THRESHOLD:
        follow_up_questions = _build_follow_up_questions(chunks, question)

    if (
        LOW_CONF_HANDOFF_TRAILING_COUNT > 0
        and low_confidence
        and _trailing_low_confidence_assistants(prior) >= LOW_CONF_HANDOFF_TRAILING_COUNT
    ):
        return _response(
            answer=HUMAN_SUPPORT_ESCALATION_MESSAGE,
            chunks=chunks,
            citations=[],
            confidence=top_score,
            low_confidence=True,
            fallback=True,
            escalate_to_human=True,
        )

    if LOW_CONFIDENCE_ASK_FIRST and low_confidence and chunks:
        fus = _build_follow_up_questions(chunks, question)
        return _response(
            answer=LOW_CONFIDENCE_ASK_FIRST_MESSAGE,
            chunks=chunks,
            citations=[],
            confidence=top_score,
            low_confidence=True,
            follow_up_questions=fus,
            clarification_only=True,
            low_confidence_ask_first=True,
        )

    titles = _chunk_titles(chunks)
    last_a = get_last_assistant_message(prior)
    routed: dict[str, Any] | None = None
    if INTENT_USE_LLM and (not chunks or low_confidence):
        routed = classify_low_confidence_intent(
            question,
            last_assistant=last_a,
            chunk_titles=titles,
        )

    if routed:
        intent = routed.get("intent")
        if intent == "greeting":
            return _response(
                answer=GREETING_MESSAGE,
                confidence=1.0,
                follow_up_questions=_greeting_follow_ups(),
                greeting_only=True,
            )
        if intent == "farewell":
            return _response(
                answer=FAREWELL_MESSAGE,
                confidence=1.0,
                farewell_only=True,
            )
        if intent == "frustration":
            return _response(
                answer=FRUSTRATION_ACK_MESSAGE,
                frustration_ack=True,
            )
        if intent == "vague_clarification":
            fus = list(routed.get("follow_up_suggestions") or [])
            if not fus and chunks:
                fus = _build_follow_up_questions(chunks, question)
            if not fus:
                fus = [
                    "Which area applies: Dynamic DNS, Managed DNS, domain, billing, or routers?",
                    "Paste any error text or hostname (redact passwords), or say what you already tried.",
                ]
            topic = infer_topic_label(prior) if prior else "your No-IP question"
            clarify_body, _ = build_vague_clarification_answer(topic)
            return _response(
                answer=clarify_body,
                chunks=chunks,
                citations=[],
                confidence=top_score,
                low_confidence=low_confidence,
                follow_up_questions=fus,
                clarification_only=True,
            )
        if intent == "support_question":
            rewrite = routed.get("query_rewrite")
            if isinstance(rewrite, str) and rewrite.strip():
                chunks = retrieve(rewrite.strip(), use_hybrid=retrieval_mode, category_filter=category_filter)
                citations = _citation_payload(chunks)
                top_score = max((float(c.get("score", 0.0)) for c in chunks), default=0.0)
                low_confidence = top_score < RETRIEVAL_SCORE_THRESHOLD
                follow_up_questions = []
                if chunks and top_score < FOLLOW_UP_SCORE_THRESHOLD:
                    follow_up_questions = _build_follow_up_questions(chunks, question)

    if low_confidence and not chunks:
        return _response(
            answer=DEFAULT_FALLBACK_MESSAGE,
            confidence=top_score,
            low_confidence=True,
            fallback=True,
        )

    generated = generate_answer(question=question, chunks=chunks)
    escalate_to_human = looks_like_refusal_answer(generated["answer"]) or bool(
        generated.get("fallback")
    )
    suppressed = should_suppress_human_escalation(question, prior)
    if escalate_to_human and suppressed:
        tail = get_last_assistant_message(prior)
        if tail.strip() and not last_assistant_is_handoff_or_system_fallback(tail):
            generated = generate_answer(
                question,
                chunks,
                conversation_tail=tail,
            )
            escalate_to_human = looks_like_refusal_answer(generated["answer"]) or bool(
                generated.get("fallback")
            )
        if escalate_to_human:
            generated = {"answer": PRODUCT_FOLLOWUP_FALLBACK_MESSAGE, "fallback": True}
            citations = []
            follow_up_questions = []
            escalate_to_human = False
    elif (
        escalate_to_human
        and not suppressed
        and chunks
        and top_score >= RETRIEVAL_SCORE_THRESHOLD
        and _ACCOUNT_PASSWORD_QUERY.search(question)
    ):
        generated = generate_answer(
            question,
            chunks,
            conversation_tail=(
                "The user is asking about No-IP account login or password reset. "
                "Use ONLY the snippets below with [S#] citations. Give concrete checklist steps "
                "(correct account email, spam/junk folder, resend reset, browser cache, etc.) "
                "when those ideas appear in the snippets. "
                "Do not output the 'insufficient verified support context' refusal unless no snippet "
                "mentions password, reset, login, or email verification at all."
            ),
        )
        escalate_to_human = looks_like_refusal_answer(generated["answer"]) or bool(
            generated.get("fallback")
        )

    if escalate_to_human:
        generated["answer"] = HUMAN_SUPPORT_ESCALATION_MESSAGE
        generated["fallback"] = True
        citations = []
        follow_up_questions = []
    if not escalate_to_human and low_confidence and not generated.get("fallback"):
        generated["answer"] += (
            "\n\nI might be missing full context for this question. "
            "Please verify with No-IP support docs."
        )

    return _response(
        answer=generated["answer"],
        citations=[] if escalate_to_human else citations,
        chunks=[] if escalate_to_human else chunks,
        confidence=top_score,
        low_confidence=low_confidence,
        fallback=generated.get("fallback", False),
        follow_up_questions=follow_up_questions,
        escalate_to_human=escalate_to_human,
    )
