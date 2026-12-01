"""
Academic Document Assistant.
Clean, ChatGPT-inspired interface in black, white, grey, and biscuit tones.
"""

import importlib
import io
import json
import os
import re
import time
import uuid
from typing import Any, Dict, List, Optional

import streamlit as st
from dotenv import load_dotenv

import rag_engine
importlib.reload(rag_engine)

from rag_engine import (
    CROSS_ENCODER_AVAILABLE,
    IDONTKNOW,
    SIMILARITY_CUTOFF,
    build_bm25_index,
    build_citation_audit_export,
    chunk_academic_pages,
    embed_single_query,
    embed_texts_batched,
    extract_document_content,
    generate_grounded_answer,
    generate_grounded_answer_stream,
    hybrid_search,
    render_page_with_highlight,
    rerank_candidates,
    verify_and_filter_citations,
)

load_dotenv()


# ---------------------------------------------------------------------------
# API Key Helper
# ---------------------------------------------------------------------------
def get_api_key() -> str:
    try:
        key = st.secrets.get("GEMINI_API_KEY", "")
        if key:
            return key.strip()
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY", "").strip()


def save_api_key_to_env(key_val: str):
    env_path = os.path.join(os.path.dirname(__file__), ".env")
    with open(env_path, "w", encoding="utf-8") as f:
        f.write(f"GEMINI_API_KEY={key_val.strip()}\n")
    load_dotenv(override=True)


# ---------------------------------------------------------------------------
# Conversation Session Helpers (One Recent Chat per Conversation)
# ---------------------------------------------------------------------------
def make_chat_title(first_message: str, max_len: int = 34) -> str:
    clean = re.sub(r"\s+", " ", (first_message or "")).strip()
    clean = re.sub(r"^[•\-·\s]+", "", clean).strip()
    if not clean:
        return "Untitled chat"
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 3].rstrip() + "..."


def create_chat_session(active_docs: Optional[List[str]] = None) -> Dict[str, Any]:
    return {
        "id": uuid.uuid4().hex[:10],
        "title": "",
        "messages": [],
        "active_docs": list(active_docs or []),
        "created_at": time.time(),
    }


def upsert_chat_session(
    sessions: List[Dict[str, Any]],
    chat_id: str,
    messages: List[Dict[str, Any]],
    active_docs: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Stores or updates one entry per conversation in sessions.
    Does not add empty conversations until the first user message is sent.
    """
    first_user_msg = next(
        (m.get("content", "") for m in messages if m.get("role") == "user" and m.get("content")),
        "",
    )
    if not first_user_msg:
        return sessions

    title = make_chat_title(first_user_msg)
    for sess in sessions:
        if sess.get("id") == chat_id:
            if not sess.get("title"):
                sess["title"] = title
            sess["messages"] = list(messages)
            sess["active_docs"] = list(active_docs or sess.get("active_docs") or [])
            return sessions

    sessions.append(
        {
            "id": chat_id,
            "title": title,
            "messages": list(messages),
            "active_docs": list(active_docs or []),
            "created_at": time.time(),
        }
    )
    return sessions


def start_new_chat_state(state: Dict[str, Any]) -> None:
    """Starts a fresh empty conversation without adding it to Recent Chats yet."""
    state["current_chat_id"] = uuid.uuid4().hex[:10]
    state["messages"] = []
    state["pending_prompt"] = None
    state["current_prompt"] = None
    state["is_generating"] = False


def switch_to_chat_state(state: Dict[str, Any], chat_id: str) -> bool:
    """Loads a saved conversation from chat_sessions by id."""
    for sess in state.get("chat_sessions", []):
        if sess.get("id") == chat_id:
            state["current_chat_id"] = chat_id
            state["messages"] = list(sess.get("messages", []))
            state["pending_prompt"] = None
            state["current_prompt"] = None
            state["is_generating"] = False
            return True
    return False


# ---------------------------------------------------------------------------
# State Initialization
# ---------------------------------------------------------------------------
def init_state():
    defaults = {
        "chunks": [],
        "metas": [],
        "embeddings": None,
        "bm25_index": None,
        "messages": [],
        "active_docs": [],
        "pdf_store": {},
        "chat_sessions": [],
        "current_chat_id": uuid.uuid4().hex[:10],
        "pending_prompt": None,
        "current_prompt": None,
        "is_generating": False,
        "is_indexing": False,
        "pending_index_files": None,
        "pending_index_sample": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_state()

# ---------------------------------------------------------------------------
# Page Configuration & Quiet ChatGPT-Inspired CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Academic Document Assistant",
    layout="wide",
    initial_sidebar_state="expanded",
)

CHATGPT_CSS = """
<style>
/* Palette:
   Main/Sidebar: #000000 | Input: #1F1F1F | Input Border: #2F2F2F
   User Bubble: #2F2F2F  | Text: #F5F1E8  | Muted: #A8A29E
   Biscuit: #D6C7A8      | Light Btn Text: #111111
*/

html, body, .stApp, [class*="css"] {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    background-color: #000000 !important;
    color: #F5F1E8 !important;
}

/* Transparent header so native sidebar expand button stays accessible with zero dead height */
header[data-testid="stHeader"],
.stAppHeader,
[data-testid="stHeader"],
[data-testid="stToolbar"] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    pointer-events: none !important;
}
[data-testid="stToolbarActions"],
[data-testid="stMainMenu"],
#MainMenu, footer, [data-testid="stFooter"],
.stDeployButton, .stAppDeployButton,
[class*="viewerBadge"], [data-testid="manage-app-button"],
[class*="ProfileButton"], [class*="floatingButton"],
[data-testid="stStatusWidget"] {
    display: none !important;
    visibility: hidden !important;
}

/* Root & Main Surface */
[data-testid="stAppViewContainer"],
[data-testid="stAppViewContainer"] > section,
[data-testid="stMain"],
.stMain, section.stMain, #Main {
    background-color: #000000 !important;
    padding-top: 0 !important;
    margin-top: 0 !important;
}

/* Centered Chat Column (max-width 768px, 24px top/side padding, 16px side padding on mobile) */
.stMainBlockContainer,
[data-testid="stMainBlockContainer"],
div.block-container,
.stMain .block-container,
section.stMain .block-container,
.main .block-container {
    max-width: 768px !important;
    width: 100% !important;
    margin: 0 auto !important;
    padding-top: 24px !important;
    padding-bottom: 104px !important;
    padding-left: 24px !important;
    padding-right: 24px !important;
    background-color: #000000 !important;
}
@media (max-width: 768px) {
    .stMainBlockContainer,
    [data-testid="stMainBlockContainer"],
    div.block-container {
        padding-left: 16px !important;
        padding-right: 16px !important;
    }
}

[data-testid="stVerticalBlock"] {
    gap: 12px !important;
}

/* Sidebar: 260px on desktop, #000000 background, clean collapse on mobile */
@media (min-width: 769px) {
    [data-testid="stSidebar"][aria-expanded="true"],
    section[data-testid="stSidebar"][aria-expanded="true"] {
        width: 260px !important;
        min-width: 260px !important;
        max-width: 260px !important;
    }
}
[data-testid="stSidebar"],
section[data-testid="stSidebar"] {
    background-color: #000000 !important;
    border-right: 1px solid #1F1F1F !important;
}
[data-testid="stSidebarHeader"], .stSidebarHeader {
    position: absolute !important;
    top: 12px !important;
    right: 12px !important;
    width: auto !important;
    height: auto !important;
    min-height: 0 !important;
    padding: 0 !important;
    margin: 0 !important;
    background: transparent !important;
    z-index: 200 !important;
}
[data-testid="stSidebarCollapseButton"] button {
    height: 28px !important;
    width: 28px !important;
    padding: 0 !important;
    background: transparent !important;
    border: 1px solid #2F2F2F !important;
    border-radius: 8px !important;
    color: #A8A29E !important;
}
[data-testid="stSidebarCollapseButton"] button:hover {
    background-color: #1F1F1F !important;
    color: #F5F1E8 !important;
}
[data-testid="stSidebarContent"],
.stSidebarContent {
    padding: 16px !important;
    margin-top: 0 !important;
}
[data-testid="stSidebarUserContent"] {
    padding-top: 0 !important;
    margin-top: 0 !important;
}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    gap: 8px !important;
}
[data-testid="stSidebar"] .stElementContainer,
[data-testid="stSidebar"] [data-testid="stElementContainer"] {
    margin: 0 !important;
    padding: 0 !important;
    position: static !important;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    margin: 0 !important;
    padding: 0 !important;
    position: static !important;
}

/* Expand sidebar button when collapsed */
[data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] {
    display: flex !important;
    visibility: visible !important;
    pointer-events: auto !important;
    position: fixed !important;
    top: 16px !important;
    left: 16px !important;
    z-index: 999999 !important;
    background-color: #000000 !important;
    border: 1px solid #2F2F2F !important;
    border-radius: 8px !important;
    padding: 6px 8px !important;
    box-shadow: none !important;
    cursor: pointer !important;
}
[data-testid="stExpandSidebarButton"]:hover,
[data-testid="stSidebarCollapsedControl"]:hover {
    background-color: #1F1F1F !important;
    border-color: #A8A29E !important;
}
[data-testid="stExpandSidebarButton"] svg,
[data-testid="stSidebarCollapsedControl"] svg {
    fill: #F5F1E8 !important;
    color: #F5F1E8 !important;
}

/* Buttons: quiet flat monochrome/biscuit, no glow, no gradients */
div[data-testid="stButton"] button {
    border-radius: 8px !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    background-color: transparent !important;
    border: 1px solid #2F2F2F !important;
    color: #F5F1E8 !important;
    padding: 8px 12px !important;
    box-shadow: none !important;
    text-align: left !important;
    justify-content: flex-start !important;
    transition: background-color 0.15s ease, border-color 0.15s ease !important;
}
div[data-testid="stButton"] button:hover {
    background-color: #1F1F1F !important;
    border-color: #A8A29E !important;
    color: #F5F1E8 !important;
    box-shadow: none !important;
    transform: none !important;
}
div[data-testid="stButton"] button[kind="primary"] {
    background-color: #F5F1E8 !important;
    border: 1px solid #F5F1E8 !important;
    color: #111111 !important;
    justify-content: center !important;
    font-weight: 600 !important;
}
div[data-testid="stButton"] button[kind="primary"]:hover {
    background-color: #D6C7A8 !important;
    border-color: #D6C7A8 !important;
    color: #111111 !important;
}
/* Tertiary buttons in sidebar for inactive Recent chats (borderless left-aligned text) */
[data-testid="stSidebar"] div[data-testid="stButton"] button[kind="tertiary"] {
    border: none !important;
    background-color: transparent !important;
    color: #A8A29E !important;
    padding: 6px 8px !important;
    font-size: 13px !important;
    font-weight: 400 !important;
    justify-content: flex-start !important;
    text-align: left !important;
}
[data-testid="stSidebar"] div[data-testid="stButton"] button[kind="tertiary"]:hover {
    background-color: #1F1F1F !important;
    color: #F5F1E8 !important;
}
/* Active recent chat (secondary button inside sidebar recent chats) */
[data-testid="stSidebar"] .active-chat-btn button {
    border: none !important;
    background-color: #1F1F1F !important;
    color: #F5F1E8 !important;
    padding: 6px 8px !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    justify-content: flex-start !important;
    text-align: left !important;
}

/* Popover & Download buttons */
[data-testid="stPopover"] button,
[data-testid="stDownloadButton"] button {
    border-radius: 8px !important;
    font-size: 13px !important;
    background-color: transparent !important;
    border: 1px solid #2F2F2F !important;
    color: #A8A29E !important;
    padding: 6px 12px !important;
    box-shadow: none !important;
}
[data-testid="stPopover"] button:hover,
[data-testid="stDownloadButton"] button:hover {
    background-color: #1F1F1F !important;
    border-color: #A8A29E !important;
    color: #F5F1E8 !important;
}

/* Chat Messages: ChatGPT authentic layout inside 720px column */
[data-testid="stChatMessageAvatarUser"],
[data-testid="stChatMessageAvatarAssistant"] {
    display: none !important;
}
[data-testid="stChatMessage"] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    margin-bottom: 24px !important;
    width: 100% !important;
}
/* User message: right-aligned compact bubble (#2F2F2F, fit-content, max 70%) */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    display: flex !important;
    justify-content: flex-end !important;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
    flex: 0 1 auto !important;
    margin: 0 0 0 auto !important;
    max-width: 70% !important;
    width: fit-content !important;
    background-color: #2F2F2F !important;
    color: #F5F1E8 !important;
    border-radius: 18px !important;
    padding: 10px 14px !important;
    font-size: 15px !important;
    line-height: 1.55 !important;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stMarkdownContainer"],
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stMarkdownContainer"] p {
    width: fit-content !important;
    margin: 0 !important;
}
/* Assistant message: left-aligned plain text, 15px, line-height 1.6 */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) [data-testid="stChatMessageContent"] {
    width: 100% !important;
    margin: 0 !important;
    background: transparent !important;
    color: #F5F1E8 !important;
    padding: 0 !important;
    font-size: 15px !important;
    line-height: 1.6 !important;
}
[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li {
    font-size: 15px !important;
    line-height: 1.6 !important;
    color: #F5F1E8 !important;
}
[data-testid="stChatMessage"] code {
    color: #D6C7A8 !important;
    background-color: #1F1F1F !important;
    padding: 2px 5px !important;
    border-radius: 4px !important;
}

/* Tiny muted dot loading indicator (no status text) */
.loading-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 999px;
    background-color: #A8A29E;
    opacity: 0.75;
    animation: pulse-dot 1.2s ease-in-out infinite;
}
@keyframes pulse-dot {
    0%, 100% { opacity: 0.3; }
    50% { opacity: 1; }
}

/* Quiet text expanders below answers and clean Settings border in sidebar */
[data-testid="stExpander"] {
    background-color: transparent !important;
    border: 1px solid #2F2F2F !important;
    border-radius: 8px !important;
    box-shadow: none !important;
}
[data-testid="stExpander"] summary {
    color: #A8A29E !important;
    font-size: 13px !important;
    padding: 8px 12px !important;
}
[data-testid="stExpander"] summary:hover {
    color: #F5F1E8 !important;
}
[data-testid="stSidebar"] [data-testid="stExpander"] {
    background-color: transparent !important;
    border: 1px solid #2F2F2F !important;
    border-radius: 8px !important;
    box-shadow: none !important;
    width: 100% !important;
}
[data-testid="stSidebar"] [data-testid="stExpander"] details {
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
}
[data-testid="stSidebar"] [data-testid="stExpander"] summary {
    padding: 10px 12px !important;
    border: none !important;
    border-radius: 8px !important;
    color: #A8A29E !important;
    font-size: 13px !important;
}
[data-testid="stSidebar"] [data-testid="stExpander"] summary:hover {
    background-color: #1F1F1F !important;
    color: #F5F1E8 !important;
}

/* File Uploader in Sidebar: single clean "Upload PDF" outline button, no duplicate label */
[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    padding: 0 !important;
    margin: 0 !important;
    background: transparent !important;
}
[data-testid="stSidebar"] [data-testid="stFileUploader"] section,
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
    background: transparent !important;
    border: none !important;
    border-radius: 0 !important;
    padding: 0 !important;
    margin: 0 !important;
    min-height: 0 !important;
    box-shadow: none !important;
    display: block !important;
}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"],
[data-testid="stSidebar"] [data-testid="stFileUploader"] section small {
    display: none !important;
}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {
    width: 100% !important;
    background-color: transparent !important;
    border: 1px solid #2F2F2F !important;
    border-radius: 8px !important;
    color: #F5F1E8 !important;
    padding: 8px 12px !important;
    font-size: 0 !important;
    line-height: 1.4 !important;
    text-align: left !important;
    display: flex !important;
    align-items: center !important;
    justify-content: flex-start !important;
    box-shadow: none !important;
}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button > * {
    display: none !important;
}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button::after {
    content: "Upload PDF";
    font-size: 13px !important;
    font-weight: 500 !important;
    color: #F5F1E8 !important;
    display: inline-block !important;
}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button:hover {
    background-color: #1F1F1F !important;
    border-color: #A8A29E !important;
}

/* Bottom Chat Input: centered 768px pill matching chat column */
[data-testid="stBottom"], .stBottom {
    background-color: #000000 !important;
    padding: 12px 0 16px 0 !important;
    border-top: none !important;
}
[data-testid="stBottom"] > div,
[data-testid="stBottomBlockContainer"] {
    max-width: 768px !important;
    width: 100% !important;
    margin: 0 auto !important;
    padding-left: 24px !important;
    padding-right: 24px !important;
    background: transparent !important;
}
@media (max-width: 768px) {
    [data-testid="stBottom"] > div,
    [data-testid="stBottomBlockContainer"] {
        padding-left: 16px !important;
        padding-right: 16px !important;
    }
}
[data-testid="stChatInput"] {
    max-width: 100% !important;
    width: 100% !important;
    margin: 0 !important;
    min-height: 56px !important;
    border-radius: 28px !important;
    background-color: #1F1F1F !important;
    border: 1px solid #2F2F2F !important;
    box-shadow: none !important;
    display: block !important;
    padding: 0 !important;
}
[data-testid="stChatInput"]:focus-within {
    border-color: #D6C7A8 !important;
    box-shadow: none !important;
}
[data-testid="stChatInput"] > div,
[data-testid="stChatInput"] > div > div {
    width: 100% !important;
    display: flex !important;
    align-items: center !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}
[data-testid="stChatInput"] [data-baseweb="textarea"],
[data-testid="stChatInput"] [data-baseweb="base-input"] {
    flex: 1 1 auto !important;
    min-width: 0 !important;
    width: 100% !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}
[data-testid="stChatInput"] textarea {
    width: 100% !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    color: #F5F1E8 !important;
    font-size: 15px !important;
    line-height: 1.4 !important;
    padding: 14px 8px 14px 20px !important;
}
[data-testid="stChatInput"] textarea::placeholder {
    color: #A8A29E !important;
}
[data-testid="stChatInput"]:has(textarea:disabled) {
    opacity: 0.55 !important;
    cursor: not-allowed !important;
}
[data-testid="stChatInput"] textarea:disabled {
    cursor: not-allowed !important;
}
[data-testid="stChatInput"] button,
[data-testid="stChatInputSubmitButton"] {
    width: 32px !important;
    height: 32px !important;
    min-width: 32px !important;
    min-height: 32px !important;
    margin-right: 8px !important;
    flex-shrink: 0 !important;
    background-color: #F5F1E8 !important;
    color: #111111 !important;
    border-radius: 999px !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
}
[data-testid="stChatInput"] button:hover,
[data-testid="stChatInputSubmitButton"]:hover {
    background-color: #D6C7A8 !important;
}
[data-testid="stChatInput"] button svg,
[data-testid="stChatInputSubmitButton"] svg {
    fill: #111111 !important;
    color: #111111 !important;
}

/* Scrollbar */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #000000; }
::-webkit-scrollbar-thumb { background: #2F2F2F; border-radius: 999px; }
::-webkit-scrollbar-thumb:hover { background: #A8A29E; }

/* Minimal custom typography classes */
.sb-brand {
    display: block;
    font-size: 15px;
    font-weight: 600;
    color: #F5F1E8;
    padding: 4px 32px 12px 2px;
    line-height: 20px;
    letter-spacing: -0.01em;
}
.sb-section {
    display: block;
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #A8A29E;
    line-height: 16px;
    margin-top: 20px;
    margin-bottom: 8px;
}
.sb-divider {
    height: 1px;
    background-color: #2F2F2F;
    margin: 12px 0;
}
.sb-muted {
    display: block;
    font-size: 12px;
    color: #A8A29E;
    line-height: 18px;
    margin-bottom: 8px;
}
.empty-state {
    text-align: center;
    padding-top: 48px;
    padding-bottom: 16px;
}
.empty-title {
    font-size: 22px;
    font-weight: 600;
    color: #F5F1E8;
    margin-bottom: 8px;
    letter-spacing: -0.02em;
}
.empty-sub {
    font-size: 14px;
    color: #A8A29E;
    margin-bottom: 24px;
}
</style>
"""

st.markdown(CHATGPT_CSS, unsafe_allow_html=True)

api_key = get_api_key()


# ---------------------------------------------------------------------------
# Ingestion & Evidence Helpers
# ---------------------------------------------------------------------------
def _clone_uploaded_files(files) -> list:
    """Copy uploaded file payloads into seeked BytesIO buffers for safe post-rerun indexing."""
    cloned = []
    for i, f in enumerate(files or []):
        name = getattr(f, "name", f"document_{i+1}.pdf")
        raw = f.getvalue() if hasattr(f, "getvalue") else f.read()
        if hasattr(f, "seek"):
            f.seek(0)
        buf = io.BytesIO(raw)
        buf.name = name
        cloned.append(buf)
    return cloned


def index_documents(files, key: str) -> bool:
    all_chunks = []
    all_metas = []
    doc_names = []
    pdf_store = {}

    with st.spinner("Indexing document text and tables..."):
        for i, f in enumerate(files):
            name = getattr(f, "name", f"document_{i+1}.pdf")
            doc_names.append(name)
            try:
                if hasattr(f, "getvalue"):
                    pdf_store[name] = f.getvalue()
                elif hasattr(f, "read"):
                    raw_b = f.read()
                    if hasattr(f, "seek"):
                        f.seek(0)
                    pdf_store[name] = raw_b
                pages, tables = extract_document_content(f)
            except Exception as e:
                st.error(f"Failed to read {name}: {e}")
                continue

            if not pages:
                st.warning(f"No extractable text found in {name}.")
                continue

            chunks, metas = chunk_academic_pages(name, pages, tables=tables, chunk_size=800, overlap=120)
            all_chunks.extend(chunks)
            all_metas.extend(metas)

        if not all_chunks:
            st.error("No readable text found in uploaded files.")
            return False

        try:
            embeddings = embed_texts_batched(all_chunks, api_key=key, batch_size=50)
        except Exception as e:
            st.error(f"Embedding failed: {e}")
            return False

        bm25_idx = build_bm25_index(all_chunks)

        st.session_state.chunks = all_chunks
        st.session_state.metas = all_metas
        st.session_state.embeddings = embeddings
        st.session_state.bm25_index = bm25_idx
        st.session_state.active_docs = doc_names
        st.session_state.pdf_store = pdf_store
        start_new_chat_state(st.session_state)
        return True


def load_sample_document(key: str) -> bool:
    sample_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_docs", "attention_mechanism_study.pdf")
    if os.path.exists(sample_path):
        with open(sample_path, "rb") as f:
            import io
            buf = io.BytesIO(f.read())
            buf.name = "attention_mechanism_study.pdf"
            return index_documents([buf], key)
    return False


def get_pdf_source(doc_name: str):
    if not doc_name:
        return None
    store = st.session_state.get("pdf_store", {})
    if doc_name in store and store[doc_name]:
        return store[doc_name]
    base = os.path.basename(doc_name)
    for folder in ("sample_docs", "documents"):
        candidate = os.path.join(os.path.dirname(os.path.abspath(__file__)), folder, base)
        if os.path.exists(candidate):
            return candidate
    return None


def render_claim_evidence_panel(evidences: List[Dict[str, Any]], verification_mode: str, msg_key: str):
    with st.expander(f"Claim Evidence ({len(evidences)}) - {verification_mode}"):
        for ev_idx, ev in enumerate(evidences):
            c_type = ev.get("chunk_type", "text")
            ev_vmode = ev.get("verification_mode", verification_mode)
            score_str = f", score {ev['support_score']:.2f}" if ev.get("support_score") is not None else ""
            doc_name = ev.get("document", "")
            page_num = ev.get("page", 1)
            st.markdown(
                f"**{ev.get('support_label', 'SUPPORTED')}** — "
                f"`[Document: {doc_name}, Page: {page_num}]` "
                f"*(type: {c_type}, {ev_vmode}{score_str})*"
            )
            st.markdown(f"Claim: {ev.get('claim', '')}")
            st.caption(f"Evidence: {ev.get('evidence_text', '')[:320]}")

            show_page = st.toggle(
                "View page evidence",
                value=False,
                key=f"view_pg_{msg_key}_{ev_idx}",
            )
            if show_page:
                pdf_src = get_pdf_source(doc_name)
                if pdf_src is None:
                    st.info(f"PDF file for '{doc_name}' is not available in the current session.")
                else:
                    render_res = render_page_with_highlight(
                        pdf_src,
                        int(page_num) if page_num else 1,
                        evidence_text=ev.get("evidence_text", ""),
                        chunk_type=c_type,
                    )
                    if render_res["ok"] and render_res["image_bytes"]:
                        if not render_res["highlighted"]:
                            st.warning(render_res["message"])
                        else:
                            st.caption(render_res["message"])
                        st.image(
                            render_res["image_bytes"],
                            caption=f"{doc_name} - Page {page_num}",
                            use_container_width=True,
                        )
                    else:
                        st.warning(render_res["message"])
            if ev_idx < len(evidences) - 1:
                st.markdown("<div class='sb-divider'></div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar (260px, #171717, Clean ChatGPT Structure)
# ---------------------------------------------------------------------------
use_reranker = True
is_busy_any = st.session_state.get("is_generating", False) or st.session_state.get("is_indexing", False)
with st.sidebar:
    # 1. Brand
    st.markdown("<div class='sb-brand'>Academic Document Assistant</div>", unsafe_allow_html=True)

    # 2. New chat button
    if st.button("New chat", use_container_width=True, type="primary", disabled=is_busy_any):
        start_new_chat_state(st.session_state)
        st.rerun()

    # 3. Documents section (normal flow, no divider cutting through text)
    if st.session_state.active_docs:
        doc_name = st.session_state.active_docs[0]
        short_name = doc_name[:28] + ("..." if len(doc_name) > 28 else "")
        st.markdown(
            f"<div class='sb-section'>Documents</div>"
            f"<div style='display:block;font-size:13px;color:#F5F1E8;font-weight:500;line-height:18px;margin-bottom:4px;'>{short_name}</div>"
            f"<div class='sb-muted'>{len(st.session_state.chunks)} passages indexed</div>",
            unsafe_allow_html=True,
        )
        with st.popover("Upload or switch PDF", use_container_width=True):
            switch_files = st.file_uploader(
                "Select PDF", type=["pdf"], accept_multiple_files=True, key="sidebar_switch_pdf"
            )
            if st.button("Index PDF", disabled=not switch_files or is_busy_any, use_container_width=True, type="primary"):
                st.session_state.pending_index_files = _clone_uploaded_files(switch_files)
                st.session_state.pending_index_sample = False
                st.session_state.is_indexing = True
                st.rerun()
    else:
        st.markdown(
            "<div class='sb-section'>Documents</div>"
            "<div class='sb-muted'>No document loaded.</div>",
            unsafe_allow_html=True,
        )
        if st.button("Load sample paper", use_container_width=True, disabled=is_busy_any):
            if not api_key:
                st.error("Please configure your API key first.")
            else:
                st.session_state.pending_index_files = None
                st.session_state.pending_index_sample = True
                st.session_state.is_indexing = True
                st.rerun()

        sidebar_upload = st.file_uploader(
            "Upload PDF",
            type=["pdf"],
            accept_multiple_files=True,
            key="sidebar_empty_upload",
            label_visibility="collapsed",
        )
        if sidebar_upload:
            if st.button("Index uploaded PDF", type="primary", use_container_width=True, disabled=is_busy_any):
                st.session_state.pending_index_files = _clone_uploaded_files(sidebar_upload)
                st.session_state.pending_index_sample = False
                st.session_state.is_indexing = True
                st.rerun()

    if st.session_state.get("is_indexing"):
        st.caption("Indexing document text and tables...")

    # 4. Recent chats section (always visible, plain text, no bullet dots)
    st.markdown("<div class='sb-section'>Recent chats</div>", unsafe_allow_html=True)
    if st.session_state.chat_sessions:
        for sess in reversed(st.session_state.chat_sessions):
            sess_id = sess["id"]
            is_active = sess_id == st.session_state.current_chat_id
            clean_title = re.sub(r"^[•\-·\s]+", "", sess["title"]).strip() or "Untitled chat"
            btn_type = "secondary" if is_active else "tertiary"
            if is_active:
                with st.container():
                    st.markdown("<div class='active-chat-btn'>", unsafe_allow_html=True)
                    if st.button(clean_title, key=f"chat_nav_{sess_id}", use_container_width=True, type="secondary"):
                        switch_to_chat_state(st.session_state, sess_id)
                        st.rerun()
                    st.markdown("</div>", unsafe_allow_html=True)
            else:
                if st.button(clean_title, key=f"chat_nav_{sess_id}", use_container_width=True, type="tertiary"):
                    switch_to_chat_state(st.session_state, sess_id)
                    st.rerun()
    else:
        st.markdown("<div class='sb-muted'>No chats yet</div>", unsafe_allow_html=True)

    # 5. Settings section at bottom area
    st.markdown("<div style='margin-top:12px;'></div>", unsafe_allow_html=True)
    with st.expander("Settings"):
        use_reranker = st.toggle(
            "Use reranker",
            value=True,
            help="Cross-Encoder reranking if available, otherwise lightweight fallback.",
        )
        engine_label = "Cross-Encoder" if CROSS_ENCODER_AVAILABLE else "Lightweight Fallback"
        st.caption(f"Engine: {engine_label}")
        if st.button("Clear all chats", use_container_width=True):
            st.session_state.chat_sessions = []
            start_new_chat_state(st.session_state)
            st.rerun()


# ---------------------------------------------------------------------------
# API Key Gate
# ---------------------------------------------------------------------------
if not api_key:
    st.markdown(
        "<div class='empty-state'>"
        "<div class='empty-title'>Academic Document Assistant</div>"
        "<div class='empty-sub'>Connect your Gemini API key to start asking grounded questions.</div>"
        "</div>",
        unsafe_allow_html=True,
    )
    with st.form("api_key_form"):
        key_input = st.text_input(
            "Gemini API Key", type="password", placeholder="Paste your Gemini API key"
        )
        submitted = st.form_submit_button("Save and continue", type="primary", use_container_width=True)
        if submitted and key_input.strip():
            save_api_key_to_env(key_input)
            st.rerun()
    st.markdown(
        "<div style='text-align:center;font-size:13px;color:#A8A29E;margin-top:8px;'>"
        "Get a free key at <a href='https://aistudio.google.com' target='_blank' style='color:#D6C7A8;'>aistudio.google.com</a>."
        "</div>",
        unsafe_allow_html=True,
    )
    st.stop()


# ---------------------------------------------------------------------------
# Main Chat Area (768px centered column)
# ---------------------------------------------------------------------------
if not st.session_state.messages and not st.session_state.get("is_generating"):
    if not st.session_state.chunks:
        st.markdown(
            "<div class='empty-state'>"
            "<div class='empty-title'>Academic Document Assistant</div>"
            "<div class='empty-sub'>Load the sample paper or upload a PDF from the sidebar to begin.</div>"
            "</div>",
            unsafe_allow_html=True,
        )
    else:
        doc_label = st.session_state.active_docs[0] if st.session_state.active_docs else "document"
        st.markdown(
            f"<div class='empty-state'>"
            f"<div class='empty-title'>Ask about {doc_label}</div>"
            f"<div class='empty-sub'>Answers are verified against cited pages with abstention control.</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            if st.button("Mathematical formulation of attention", use_container_width=True):
                st.session_state.pending_prompt = "What is the mathematical formulation of attention?"
                st.rerun()
            if st.button("Summarize Table 1 benchmark results", use_container_width=True):
                st.session_state.pending_prompt = "Summarize the benchmark results and speedup in Table 1."
                st.rerun()
        with col_s2:
            if st.button("Optimizer and training hyperparameters", use_container_width=True):
                st.session_state.pending_prompt = "What optimizer and hyperparameters were used for training?"
                st.rerun()
            if st.button("Computational limitations of the model", use_container_width=True):
                st.session_state.pending_prompt = "What are the computational limitations of this self-attention architecture?"
                st.rerun()


# Render Conversation Messages
last_assistant_idx = max(
    (i for i, m in enumerate(st.session_state.messages) if m.get("role") == "assistant"),
    default=-1,
)
for msg_idx, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            if msg.get("abstention_reason"):
                st.caption(msg["abstention_reason"])
            if msg.get("evidences"):
                v_mode = msg.get("verification_mode", "semantic")
                render_claim_evidence_panel(msg["evidences"], v_mode, f"hist_{msg_idx}")
            if msg.get("sources"):
                ret_mode_str = f" - {msg['retrieval_mode']}" if msg.get("retrieval_mode") else ""
                with st.expander(f"Verified Sources ({len(msg['sources'])}){ret_mode_str}"):
                    for text, meta, rrf_score, cos_score in msg["sources"]:
                        badge = " [Table]" if meta.get("chunk_type") == "table" else (" [Figure Caption]" if meta.get("chunk_type") == "figure_caption" else "")
                        st.markdown(f"**{meta['doc']}** (Page {meta['page']}){badge} — Relevance: {cos_score:.2f}")
                        st.caption(text[:300] + ("..." if len(text) > 300 else ""))
                        st.markdown("<div class='sb-divider'></div>", unsafe_allow_html=True)
            if msg_idx == last_assistant_idx and (msg.get("audit_claims") is not None or msg.get("abstention_reason")):
                audit_payload = build_citation_audit_export(
                    question=msg.get("question", ""),
                    final_answer=msg.get("content", ""),
                    audit_claims=msg.get("audit_claims", msg.get("evidences", [])),
                    verification_mode=msg.get("verification_mode", "semantic_gemini"),
                    abstention_reason=msg.get("abstention_reason"),
                )
                st.download_button(
                    label="Export Citation Audit (JSON)",
                    data=json.dumps(audit_payload, indent=2),
                    file_name="citation_audit_report.json",
                    mime="application/json",
                    key=f"export_audit_{msg_idx}",
                )


# ---------------------------------------------------------------------------
# Single Bottom Chat Input (Always the Only Input on Screen)
# ---------------------------------------------------------------------------
is_busy = st.session_state.get("is_generating", False) or st.session_state.get("is_indexing", False)

submitted_text = None
if st.session_state.get("pending_prompt") and not is_busy:
    submitted_text = st.session_state.pending_prompt
    st.session_state.pending_prompt = None

input_placeholder = (
    "Indexing documents..."
    if st.session_state.get("is_indexing")
    else "Ask a question about your documents..."
)
typed_input = st.chat_input(
    input_placeholder,
    key="main_chat_input",
    disabled=is_busy,
)

if typed_input and not is_busy:
    submitted_text = typed_input

if submitted_text and not is_busy:
    st.session_state.messages.append({"role": "user", "content": submitted_text})
    upsert_chat_session(
        st.session_state.chat_sessions,
        st.session_state.current_chat_id,
        st.session_state.messages,
        st.session_state.active_docs,
    )
    st.session_state.current_prompt = submitted_text
    st.session_state.is_generating = True
    st.rerun()


# ---------------------------------------------------------------------------
# Deferred Document Indexing (Runs After Disabled Chat Input Renders)
# ---------------------------------------------------------------------------
if st.session_state.get("is_indexing"):
    try:
        if st.session_state.get("pending_index_sample"):
            load_sample_document(api_key)
        elif st.session_state.get("pending_index_files"):
            index_documents(st.session_state.pending_index_files, api_key)
    finally:
        st.session_state.is_indexing = False
        st.session_state.pending_index_files = None
        st.session_state.pending_index_sample = False
    st.rerun()


# ---------------------------------------------------------------------------
# Assistant Generation Engine (Buffered & Verified Before Display, No Status Text)
# ---------------------------------------------------------------------------
if st.session_state.get("is_generating") and st.session_state.get("current_prompt"):
    prompt_to_answer = st.session_state.current_prompt

    with st.chat_message("assistant"):
        dot_slot = st.empty()
        dot_slot.markdown("<span class='loading-dot'></span>", unsafe_allow_html=True)

        sources = []
        retrieved_triples = []
        retrieval_mode = "Direct Response"

        if st.session_state.chunks:
            q_vec = embed_single_query(prompt_to_answer, api_key)
            top_k = 4
            candidate_k = top_k * 2 if use_reranker else top_k
            hits = hybrid_search(
                query=prompt_to_answer,
                query_vec=q_vec,
                matrix=st.session_state.embeddings,
                chunks=st.session_state.chunks,
                bm25_index=st.session_state.bm25_index,
                k=candidate_k,
                dense_weight=0.6,
                sparse_weight=0.4,
            )
            if hits:
                hits, retrieval_mode = rerank_candidates(
                    query=prompt_to_answer,
                    candidates=hits,
                    chunks=st.session_state.chunks,
                    top_k=top_k,
                    use_reranker=use_reranker,
                )

            top_cosine = hits[0][2] if hits else 0.0
            if hits and top_cosine >= SIMILARITY_CUTOFF:
                retrieved_triples = [
                    (st.session_state.chunks[idx], st.session_state.metas[idx], cos_score)
                    for idx, rrf_score, cos_score, bm25_score in hits
                ]
                sources = [
                    (st.session_state.chunks[idx], st.session_state.metas[idx], rrf_score, cos_score)
                    for idx, rrf_score, cos_score, bm25_score in hits
                ]
            else:
                retrieval_mode += " [Low Confidence]"

        try:
            stream = generate_grounded_answer_stream(
                query=prompt_to_answer,
                retrieved_chunks=retrieved_triples,
                api_key=api_key,
                chat_history=st.session_state.messages[:-1],
                active_docs=st.session_state.active_docs,
            )
            raw_answer = "".join(chunk for chunk in stream if isinstance(chunk, str)).strip()
        except Exception:
            raw_answer = generate_grounded_answer(
                query=prompt_to_answer,
                retrieved_chunks=retrieved_triples,
                api_key=api_key,
                chat_history=st.session_state.messages[:-1],
                active_docs=st.session_state.active_docs,
                verify_citations=False,
            )

        if not raw_answer or not isinstance(raw_answer, str):
            raw_answer = IDONTKNOW

        final_answer = raw_answer
        cit_stats: Dict[str, Any] = {}
        if retrieved_triples and not raw_answer.startswith(IDONTKNOW):
            verified_answer, is_grounded, cit_stats = verify_and_filter_citations(
                raw_answer,
                retrieved_triples,
                st.session_state.active_docs,
                api_key=api_key,
                use_semantic=True,
            )
            final_answer = verified_answer

        # Clear dot indicator and display only the verified final answer
        dot_slot.empty()
        st.markdown(final_answer)

        is_valid_answer = not final_answer.startswith(IDONTKNOW)
        abstention_reason = (
            cit_stats.get("abstention_reason")
            or ("No supported evidence found in the uploaded documents." if not is_valid_answer else None)
        )
        evidences = cit_stats.get("evidences", []) if is_valid_answer else []
        audit_claims = cit_stats.get("audit_claims", evidences)
        verification_mode = cit_stats.get("verification_mode", "semantic_gemini")

        if abstention_reason:
            st.caption(abstention_reason)

        if evidences and is_valid_answer:
            render_claim_evidence_panel(evidences, verification_mode, "live")

        if sources and is_valid_answer:
            with st.expander(f"Verified Sources ({len(sources)}) - {retrieval_mode}"):
                for text, meta, rrf_score, cos_score in sources:
                    badge = " [Table]" if meta.get("chunk_type") == "table" else (" [Figure Caption]" if meta.get("chunk_type") == "figure_caption" else "")
                    st.markdown(f"**{meta['doc']}** (Page {meta['page']}){badge} — Relevance: {cos_score:.2f}")
                    st.caption(text[:300] + ("..." if len(text) > 300 else ""))
                    st.markdown("<div class='sb-divider'></div>", unsafe_allow_html=True)

        st.session_state.messages.append({
            "role": "assistant",
            "content": final_answer,
            "sources": sources if is_valid_answer else [],
            "retrieval_mode": retrieval_mode,
            "evidences": evidences,
            "audit_claims": audit_claims,
            "question": prompt_to_answer,
            "verification_mode": verification_mode,
            "abstention_reason": abstention_reason,
        })
        upsert_chat_session(
            st.session_state.chat_sessions,
            st.session_state.current_chat_id,
            st.session_state.messages,
            st.session_state.active_docs,
        )

    st.session_state.current_prompt = None
    st.session_state.is_generating = False
    st.rerun()
