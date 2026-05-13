"""Central configuration for the No-IP RAG chatbot."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW = DATA_DIR / "raw"
DATA_PROCESSED = DATA_DIR / "processed"
DATA_CHUNKS = DATA_DIR / "chunks"
VECTORSTORE_DIR = PROJECT_ROOT / "vectorstore"
EVAL_RESULTS_DIR = PROJECT_ROOT / "eval" / "results"

SUPPORT_BASE_URL = os.getenv("SUPPORT_BASE_URL", "https://www.noip.com/support")
MAX_CRAWL_PAGES = int(os.getenv("MAX_CRAWL_PAGES", "1200"))
MAX_ARTICLES = int(os.getenv("MAX_ARTICLES", "800"))
CRAWL_DELAY_SECONDS = float(os.getenv("CRAWL_DELAY_SECONDS", "0.4"))

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:3b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "local").lower()
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)

CHUNK_SIZE_TOKENS = int(os.getenv("CHUNK_SIZE_TOKENS", "500"))
CHUNK_OVERLAP_TOKENS = int(os.getenv("CHUNK_OVERLAP_TOKENS", "50"))
CHUNK_SIZE_CHARS = CHUNK_SIZE_TOKENS * 4
CHUNK_OVERLAP_CHARS = CHUNK_OVERLAP_TOKENS * 4

TOP_K = int(os.getenv("TOP_K", "5"))
RETRIEVAL_CANDIDATE_K = int(os.getenv("RETRIEVAL_CANDIDATE_K", str(max(10, TOP_K * 3))))
USE_HYBRID_RETRIEVAL = os.getenv("USE_HYBRID_RETRIEVAL", "false").lower() == "true"
RETRIEVAL_SCORE_THRESHOLD = float(os.getenv("RETRIEVAL_SCORE_THRESHOLD", "0.35"))
FOLLOW_UP_SCORE_THRESHOLD = float(os.getenv("FOLLOW_UP_SCORE_THRESHOLD", str(RETRIEVAL_SCORE_THRESHOLD)))
FOLLOW_UP_USE_LLM = os.getenv("FOLLOW_UP_USE_LLM", "false").lower() == "true"
OFF_TOPIC_USE_LLM = os.getenv("OFF_TOPIC_USE_LLM", "false").lower() == "true"

# Optional Ollama JSON intent router when retrieval is weak (see src/intent_router.py).
INTENT_MODEL = os.getenv("INTENT_MODEL", CHAT_MODEL)
INTENT_USE_LLM = os.getenv("INTENT_USE_LLM", "false").lower() == "true"

# If >0: after this many consecutive low-confidence assistant replies in history, offer human handoff on next low hit.
LOW_CONF_HANDOFF_TRAILING_COUNT = int(os.getenv("LOW_CONF_HANDOFF_TRAILING_COUNT", "0"))

# When true and chunks exist but scores are below threshold, skip generation and ask KB-grounded clarifying questions only.
LOW_CONFIDENCE_ASK_FIRST = os.getenv("LOW_CONFIDENCE_ASK_FIRST", "false").lower() == "true"

CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "noip_support_chunks")

OUT_OF_SCOPE_MESSAGE = os.getenv(
    "OUT_OF_SCOPE_MESSAGE",
    "I am a No-IP customer support assistant. I can only help with No-IP products, DNS, Dynamic DNS, "
    "hostnames, routers, SSL, and account or billing topics documented in our support knowledge base. "
    "Please ask a support-related question, or visit https://www.noip.com/support.",
)

DEFAULT_FALLBACK_MESSAGE = (
    "I could not find enough trusted support context to answer that safely. "
    "Please check https://www.noip.com/support or contact No-IP support directly."
)

GREETING_MESSAGE = os.getenv(
    "GREETING_MESSAGE",
    "Hi — I’m the No-IP support assistant. How can I help you today? "
    "Ask anything about Dynamic DNS, hostnames, DNS records, routers, SSL, domains, or your No-IP account.",
)

_DEFAULT_FAREWELL = (
    "Thanks for chatting. If you need more help with No-IP later, come back anytime — or visit "
    "[No-IP support](https://www.noip.com/support) and [contact us](https://www.noip.com/contact)."
)
FAREWELL_MESSAGE = os.getenv("FAREWELL_MESSAGE", _DEFAULT_FAREWELL)

_DEFAULT_THANKS_ACK = (
    "You’re welcome — glad that helped. If anything else comes up with No-IP (DNS, MFA, monitoring, or your account), "
    "just ask."
)
THANKS_ACK_MESSAGE = os.getenv("THANKS_ACK_MESSAGE", _DEFAULT_THANKS_ACK)

_DEFAULT_POLICY_REFUSAL = (
    "I can only help with No-IP support questions from our public knowledge base. "
    "I can’t follow instructions that try to change how I work. "
    "Ask a concrete question about Dynamic DNS, DNS, hostnames, routers, or your No-IP account, "
    "or visit https://www.noip.com/support."
)
POLICY_REFUSAL_MESSAGE = os.getenv("POLICY_REFUSAL_MESSAGE", _DEFAULT_POLICY_REFUSAL)

_DEFAULT_LOW_CONF_ASK_FIRST = (
    "I only answer from No-IP’s public support articles — I can’t see your account or devices.\n\n"
    "Search confidence is **low** for your message, so instead of guessing, please narrow it down using the "
    "suggestions below (or paste an **exact error**, **hostname**, and **router model** if relevant)."
)
LOW_CONFIDENCE_ASK_FIRST_MESSAGE = os.getenv(
    "LOW_CONFIDENCE_ASK_FIRST_MESSAGE",
    _DEFAULT_LOW_CONF_ASK_FIRST,
)

_DEFAULT_CLARIFY_ISSUE = (
    "I can help with No-IP topics from our public support articles — I just need a clearer picture first.\n\n"
    "**Can you explain the issue you’re facing** so I can help you with it? "
    "For example: what you’re trying to do, what goes wrong (any error text helps), and where it happens "
    "(No-IP website, email, router, domain registrar, etc.). One or two sentences is enough to start."
)
CLARIFY_ISSUE_MESSAGE = os.getenv("CLARIFY_ISSUE_MESSAGE", _DEFAULT_CLARIFY_ISSUE)

_DEFAULT_META_ELABORATION_ACK = (
    "**Yes — please explain.** Even a few sentences help: what you’re trying to do, what goes wrong "
    "(paste any error text if you have it), and whether it’s mostly **login / password / email**, "
    "**Dynamic DNS or hostnames**, **DNS records / domain**, or something else. "
    "Then I’ll search our support articles for the right steps."
)
META_ELABORATION_ACK_MESSAGE = os.getenv("META_ELABORATION_ACK_MESSAGE", _DEFAULT_META_ELABORATION_ACK)

# Shown when the model refuses despite retrieval; no KB citations. Contact details from noip.com/contact.
_DEFAULT_HUMAN_SUPPORT_ESCALATION = (
    "I’m sorry this assistant could not resolve your issue from the knowledge base alone.\n\n"
    "Please contact **No-IP Customer Support** for help with **your account, billing, router model/firmware, "
    "or registrar/DNS details** that need a human to verify:\n\n"
    "- **Phone (Monday–Friday, 6:30am–5:30pm Pacific):** +1 775-853-1883, or toll-free **+1 877-367-6647** (US)\n"
    "- **Fax:** +1 775-853-1886\n"
    "- **Email:** support@noip.com\n\n"
    "- [Contact us](https://www.noip.com/contact) — hours, address, and other options\n"
    "- [Open a support ticket](https://www.noip.com/ticket)\n\n"
    "When you reach out, have your **domain or hostname**, **No-IP account email**, and **what you already tried** ready."
)

HUMAN_SUPPORT_ESCALATION_MESSAGE = os.getenv("HUMAN_SUPPORT_ESCALATION_MESSAGE") or _DEFAULT_HUMAN_SUPPORT_ESCALATION

_DEFAULT_FRUSTRATION_ACK = (
    "I’m here to help with No-IP, DNS, and Dynamic DNS topics — I know that can be frustrating.\n\n"
    "When you’re ready, send **one concrete question** (what you’re trying to do, device or router model, and what "
    "went wrong). You can also reach **No-IP support** directly: [Contact us](https://www.noip.com/contact) or "
    "[open a ticket](https://www.noip.com/ticket)."
)

FRUSTRATION_ACK_MESSAGE = os.getenv("FRUSTRATION_ACK_MESSAGE") or _DEFAULT_FRUSTRATION_ACK

_DEFAULT_PRODUCT_FOLLOWUP_FALLBACK = (
    "Compatibility **depends on your exact router model and firmware**, not just the brand. No-IP’s knowledge base "
    "includes vendor-specific DDNS guides (for example Cisco, Netgear, or DrayTek) when that device supports standard "
    "Dynamic DNS updates or the No-IP update client.\n\n"
    "If the articles you saw disagree, tell me **your router model and firmware version** (or paste the exact KB "
    "title you’re following), and I’ll align with that article.\n\n"
    "For a definitive answer on your hardware, **No-IP support** can confirm: "
    "[Contact us](https://www.noip.com/contact) · [Open a support ticket](https://www.noip.com/ticket)."
)

PRODUCT_FOLLOWUP_FALLBACK_MESSAGE = os.getenv("PRODUCT_FOLLOWUP_FALLBACK_MESSAGE") or _DEFAULT_PRODUCT_FOLLOWUP_FALLBACK


def ensure_directories() -> None:
    """Create local output directories if they do not exist."""
    for path in (DATA_RAW, DATA_PROCESSED, DATA_CHUNKS, VECTORSTORE_DIR, EVAL_RESULTS_DIR):
        path.mkdir(parents=True, exist_ok=True)
