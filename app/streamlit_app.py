"""Streamlit chat UI for No-IP support RAG assistant."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.chain import ask


SUGGESTED_QUESTIONS = [
    "How do I configure Dynamic DNS on my router?",
    "What should I do if my hostname expired?",
    "How do I update my No-IP DUC credentials?",
    "What is the difference between Free and Enhanced DNS?",
]

_EMPTY_CHAT_WELCOME = (
    "Hi — how can I help you today? Ask about **Dynamic DNS**, **hostnames**, **DNS records**, "
    "**routers**, **SSL**, **domains**, or your **No-IP account**. When you ask a support question, "
    "I search our knowledge base and reply with grounded steps and **Sources** links."
)

# Palette aligned with noip.com homepage: lime CTA green, white hero, light cyan blocks, charcoal text
_NOIP_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;600;700&display=swap');
    :root {
        --noip-brand: #8cc63f;
        --noip-brand-hover: #7ab338;
        --noip-brand-active: #6a9e2e;
        --noip-bg: #ffffff;
        --noip-surface: #f0faff;
        --noip-surface-strong: #e3f4fc;
        --noip-border: #c8e6f0;
        --noip-border-soft: #e2eef5;
        --noip-text: #333333;
        --noip-muted: #5c6670;
        --noip-link: #5a9428;
    }
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stVerticalBlock"] {
        font-family: "Source Sans 3", "Source Sans Pro", system-ui, -apple-system, sans-serif !important;
    }
    .stApp {
        background: var(--noip-bg);
        color: var(--noip-text);
    }
    [data-testid="stHeader"] {
        background-color: var(--noip-bg);
        border-bottom: 1px solid var(--noip-border-soft);
    }
    [data-testid="stToolbar"] {
        background-color: #f8fafc;
        border-bottom: 1px solid var(--noip-border-soft);
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, var(--noip-surface) 0%, #e8f5fb 100%);
        border-right: 1px solid var(--noip-border);
    }
    [data-testid="stSidebar"] .stMarkdown { color: var(--noip-text); }
    h1, h2, h3 { color: var(--noip-text) !important; font-weight: 700 !important; }
    .stCaption, [data-testid="stCaption"] { color: var(--noip-muted) !important; }
    div[data-testid="stChatMessage"] {
        background-color: var(--noip-surface) !important;
        border: 1px solid var(--noip-border) !important;
        border-radius: 12px !important;
    }
    a { color: var(--noip-link) !important; }
    a:hover { color: var(--noip-brand-hover) !important; }
    .stButton > button {
        background-color: var(--noip-brand) !important;
        color: #ffffff !important;
        border: 1px solid var(--noip-brand) !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }
    .stButton > button:hover {
        background-color: var(--noip-brand-hover) !important;
        border-color: var(--noip-brand-hover) !important;
        color: #ffffff !important;
    }
    .stButton > button:active {
        background-color: var(--noip-brand-active) !important;
        border-color: var(--noip-brand-active) !important;
    }
    .stButton > button:disabled {
        background-color: #c5d9b8 !important;
        border-color: #b8cfaa !important;
        color: #f8faf8 !important;
    }
    [data-testid="stChatInput"] textarea {
        background-color: var(--noip-bg) !important;
        color: var(--noip-text) !important;
        border: 1px solid var(--noip-border-soft) !important;
        border-radius: 10px !important;
    }
    [data-testid="stChatInputSubmitButton"] button {
        background-color: var(--noip-brand) !important;
        border-color: var(--noip-brand) !important;
        color: #ffffff !important;
    }
    [data-testid="stChatInputSubmitButton"] button:hover {
        background-color: var(--noip-brand-hover) !important;
        border-color: var(--noip-brand-hover) !important;
    }
    .stSpinner > div {
        border-top-color: var(--noip-brand) !important;
    }
    div[data-testid="stMarkdownContainer"] p,
    div[data-testid="stMarkdownContainer"] li {
        color: var(--noip-text);
    }
    [data-testid="stAlert"] {
        background-color: var(--noip-surface) !important;
        border: 1px solid var(--noip-border) !important;
        color: var(--noip-text) !important;
    }
    [data-testid="stAlert"] p { color: var(--noip-text) !important; }
    .stWarning {
        border-left: 4px solid var(--noip-brand) !important;
    }
</style>
"""


def _render_citations(citations: list[dict], *, skip_empty_message: bool = False) -> None:
    if not citations:
        if not skip_empty_message:
            st.caption("No sources were available for this answer.")
        return
    st.markdown("**Sources**")
    for citation in citations:
        label = citation.get("label", "S?")
        title = citation.get("title") or "No title"
        url = citation.get("url") or "#"
        score = citation.get("score", 0.0)
        st.markdown(f"- [{label}] [{title}]({url}) · score `{score}`")


def _render_follow_ups(
    follow_ups: list[str],
    message_index: int,
    busy: bool,
    *,
    greeting_only: bool = False,
    farewell_only: bool = False,
    clarification_only: bool = False,
) -> None:
    if not follow_ups:
        return
    if farewell_only:
        st.info("Optional next steps:")
    elif greeting_only:
        st.info("Pick a topic to get started (optional):")
    elif clarification_only:
        st.info("Add a bit more detail — or tap a prompt to edit and send:")
    else:
        st.info("Retrieval confidence is low. Pick a follow-up so we can narrow your issue:")
    cols = st.columns(min(2, len(follow_ups)))
    for j, fq in enumerate(follow_ups):
        col = cols[j % len(cols)]
        with col:
            key = f"followup_{message_index}_{j}_{abs(hash(fq)) % 10000000}"
            if st.button(fq, key=key, use_container_width=True, disabled=busy):
                st.session_state.messages.append({"role": "user", "content": fq})
                st.session_state.pending_question = fq.strip()
                st.rerun()


def _append_assistant_from_response(response: dict) -> None:
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response["answer"],
            "citations": response.get("citations", []),
            "follow_up_questions": response.get("follow_up_questions") or [],
            "out_of_scope": bool(response.get("out_of_scope")),
            "greeting_only": bool(response.get("greeting_only")),
            "farewell_only": bool(response.get("farewell_only")),
            "thanks_ack_only": bool(response.get("thanks_ack_only")),
            "clarification_only": bool(response.get("clarification_only")),
            "escalate_to_human": bool(response.get("escalate_to_human")),
            "frustration_ack": bool(response.get("frustration_ack")),
            "policy_blocked": bool(response.get("policy_blocked")),
            "low_confidence": bool(response.get("low_confidence")),
            "low_confidence_ask_first": bool(response.get("low_confidence_ask_first")),
        }
    )


def main() -> None:
    st.set_page_config(page_title="No-IP AI Support Chatbot", page_icon=":robot_face:", layout="centered")
    st.markdown(_NOIP_CSS, unsafe_allow_html=True)

    st.title("No-IP AI Support Chatbot")
    st.caption("Grounded answers from No-IP support articles with source citations.")

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None

    busy = st.session_state.pending_question is not None

    with st.sidebar:
        st.subheader("Suggested questions")
        for si, suggestion in enumerate(SUGGESTED_QUESTIONS):
            if st.button(suggestion, use_container_width=True, disabled=busy, key=f"side_suggest_{si}"):
                st.session_state.messages.append({"role": "user", "content": suggestion})
                st.session_state.pending_question = suggestion.strip()
                st.rerun()

    if not st.session_state.messages and not busy:
        with st.chat_message("assistant"):
            st.markdown(_EMPTY_CHAT_WELCOME)

    for i, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                g_only = bool(message.get("greeting_only"))
                f_only = bool(message.get("farewell_only"))
                t_ack = bool(message.get("thanks_ack_only"))
                c_only = bool(message.get("clarification_only"))
                hide_sources = bool(
                    message.get("out_of_scope")
                    or message.get("escalate_to_human")
                    or message.get("frustration_ack")
                    or message.get("policy_blocked")
                    or g_only
                    or f_only
                    or t_ack
                    or c_only
                )
                if not hide_sources and message.get("citations"):
                    _render_citations(message["citations"])
                if message.get("follow_up_questions") and not message.get("frustration_ack"):
                    _render_follow_ups(
                        message["follow_up_questions"],
                        i,
                        busy,
                        greeting_only=g_only,
                        farewell_only=f_only,
                        clarification_only=c_only,
                    )

    if st.session_state.pending_question:
        pending = st.session_state.pending_question
        prior_messages = [m for m in st.session_state.messages if m.get("role") in ("user", "assistant")]
        if prior_messages and prior_messages[-1].get("role") == "user" and prior_messages[-1].get("content") == pending:
            chat_history = prior_messages[:-1]
        else:
            chat_history = prior_messages

        with st.chat_message("assistant"):
            with st.spinner("Generating answer…"):
                response = ask(pending, chat_history=chat_history)
            st.markdown(response["answer"])
            if response.get("out_of_scope"):
                st.caption("This assistant only answers No-IP support topics.")
            elif response.get("policy_blocked"):
                st.caption("This message can’t be processed as a support request.")
            elif response.get("escalate_to_human"):
                pass
            elif response.get("frustration_ack"):
                pass
            elif response.get("greeting_only"):
                pass
            elif response.get("farewell_only"):
                pass
            elif response.get("thanks_ack_only"):
                pass
            elif response.get("clarification_only"):
                if response.get("low_confidence_ask_first"):
                    st.caption(
                        "The knowledge base was searched, but confidence was low — no synthesized answer. "
                        "Use the suggestions below to narrow your question."
                    )
                else:
                    st.caption(
                        "No knowledge-base search for this message — tell us more and we’ll look up the right articles."
                    )
            elif response.get("low_confidence") and not response.get("frustration_ack"):
                st.warning("Low confidence retrieval. Please verify using official No-IP docs.")
            hide_sources = bool(
                response.get("out_of_scope")
                or response.get("escalate_to_human")
                or response.get("frustration_ack")
                or response.get("policy_blocked")
                or response.get("greeting_only")
                or response.get("farewell_only")
                or response.get("thanks_ack_only")
                or response.get("clarification_only")
            )
            if not hide_sources and response.get("citations"):
                _render_citations(response["citations"])
            if response.get("follow_up_questions") and not response.get("frustration_ack"):
                _render_follow_ups(
                    response["follow_up_questions"],
                    len(st.session_state.messages),
                    busy=False,
                    greeting_only=bool(response.get("greeting_only")),
                    farewell_only=bool(response.get("farewell_only")),
                    clarification_only=bool(response.get("clarification_only")),
                )
        _append_assistant_from_response(response)
        st.session_state.pending_question = None
        st.rerun()

    user_input = st.chat_input("Ask a No-IP support question", disabled=busy)
    if user_input and not busy:
        st.session_state.messages.append({"role": "user", "content": user_input})
        st.session_state.pending_question = user_input.strip()
        st.rerun()


if __name__ == "__main__":
    main()
