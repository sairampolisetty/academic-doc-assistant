"""
Academic Document Assistant — Dark Neomorphism Edition.
Unique neomorphic dark-glass interface with glowing accents.
Left sidebar drawer | Claim-level citations | Anti-hallucination cutoff.
"""

import importlib
import json
import os
import time
from typing import Any, Dict, List, Tuple

import numpy as np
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
# State Management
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
        "recent_queries": [],
        "pending_prompt": None,
        "current_prompt": None,
        "is_generating": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_state()

# ---------------------------------------------------------------------------
# Page Configuration — Dark Neomorphism Theme
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Academic AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

NEO_CSS = """
<style>
/* ═══════════════════════════════════════════════════════════════════
   DARK NEOMORPHISM — Base: #0e0e14, Raise: +shadow, Inset: -shadow
   Accent: #7c5ef5 / #a78bfa glow
═══════════════════════════════════════════════════════════════════ */

/* 0. Reset & font */
*, *::before, *::after { box-sizing: border-box; }
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: #0e0e14 !important;
    color: #d1d5db !important;
}

/* 1. Transparent Streamlit Header (0 layout space, preserves native expand button) */
header[data-testid="stHeader"],
.stAppHeader,
[data-testid="stHeader"],
[data-testid="stToolbar"] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    pointer-events: none !important;
    height: auto !important;
}
[data-testid="stToolbarActions"],
[data-testid="stMainMenu"],
#MainMenu, footer, [data-testid="stFooter"],
.stDeployButton, .stAppDeployButton,
[class*="viewerBadge"], [data-testid="manage-app-button"],
[class*="ProfileButton"], [class*="floatingButton"],
[data-testid="stStatusWidget"] {
    display: none !important; visibility: hidden !important;
}

/* 2. App background & zero top padding */
[data-testid="stAppViewContainer"],
[data-testid="stAppViewContainer"] > section,
[data-testid="stMain"],
.stMain, section.stMain, #Main {
    background: #0e0e14 !important;
    padding-top: 0 !important; margin-top: 0 !important;
}

/* 3. Main block container */
.stMainBlockContainer,
[data-testid="stMainBlockContainer"],
div.block-container,
.stMain .block-container,
section.stMain .block-container,
.main .block-container {
    max-width: 52rem !important;
    margin: 0 auto !important;
    padding-top: 0.9rem !important;
    padding-bottom: 6.5rem !important;
    padding-left: 1.5rem !important;
    padding-right: 1.5rem !important;
    background: transparent !important;
}
@media (max-width: 768px) {
    .stMainBlockContainer,
    [data-testid="stMainBlockContainer"],
    div.block-container { padding: 0.7rem 0.8rem 6.5rem 0.8rem !important; }
}

/* Tight vertical rhythm in main area */
[data-testid="stVerticalBlock"],
[data-testid="stVerticalBlockBorderWrapper"],
.stElementContainer { gap: 0.55rem !important; }

/* 4. SIDEBAR */
[data-testid="stSidebar"],
section[data-testid="stSidebar"] {
    background: #0e0e14 !important;
    border-right: 1px solid rgba(124, 94, 245, 0.12) !important;
}

/* sidebar header: position to top-right, no dead height */
[data-testid="stSidebarHeader"], .stSidebarHeader {
    position: absolute !important;
    top: 0.5rem !important; right: 0.5rem !important;
    width: auto !important; height: auto !important;
    min-height: 0 !important; padding: 0 !important; margin: 0 !important;
    background: transparent !important; z-index: 200 !important;
}
[data-testid="stSidebarCollapseButton"] button {
    height: 1.65rem !important; width: 1.65rem !important;
    padding: 0 !important; margin: 0 !important;
    background: rgba(124, 94, 245, 0.08) !important;
    border: 1px solid rgba(124, 94, 245, 0.2) !important;
    border-radius: 7px !important;
    display: flex !important; align-items: center !important; justify-content: center !important;
    transition: all 0.2s ease !important;
}
[data-testid="stSidebarCollapseButton"] button:hover {
    background: rgba(124, 94, 245, 0.18) !important;
    border-color: #7c5ef5 !important;
    box-shadow: 0 0 10px rgba(124, 94, 245, 0.3) !important;
}

[data-testid="stSidebarContent"],
.stSidebarContent {
    padding-top: 0.9rem !important;
    padding-left: 1.15rem !important;
    padding-right: 1.15rem !important;
    padding-bottom: 1.2rem !important;
    margin-top: 0 !important;
}
[data-testid="stSidebarUserContent"] { padding-top: 0 !important; margin-top: 0 !important; }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.95rem !important; }
[data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] { gap: 0.95rem !important; }
[data-testid="stSidebar"] .stElementContainer { margin-bottom: 0.1rem !important; }

/* Sidebar toggle when collapsed (Streamlit 1.67 uses stExpandSidebarButton) */
[data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] {
    display: flex !important; visibility: visible !important;
    pointer-events: auto !important;
    position: fixed !important; top: 0.75rem !important; left: 0.75rem !important;
    z-index: 999999 !important;
    background: #17172a !important;
    border: 1px solid rgba(124, 94, 245, 0.4) !important;
    border-radius: 10px !important; padding: 6px 8px !important;
    box-shadow: 4px 4px 12px rgba(0,0,0,0.6), -2px -2px 6px rgba(255,255,255,0.03),
                0 0 14px rgba(124, 94, 245, 0.18) !important;
    transition: all 0.2s ease !important;
    cursor: pointer !important;
}
[data-testid="stExpandSidebarButton"]:hover,
[data-testid="stSidebarCollapsedControl"]:hover,
[data-testid="collapsedControl"]:hover {
    background: #1f1f38 !important;
    border-color: #7c5ef5 !important;
    box-shadow: 0 0 18px rgba(124, 94, 245, 0.45), 4px 4px 12px rgba(0,0,0,0.6) !important;
}
[data-testid="stExpandSidebarButton"] svg,
[data-testid="stSidebarCollapsedControl"] svg,
[data-testid="collapsedControl"] svg {
    fill: #c4b5fd !important;
    color: #c4b5fd !important;
}

/* 5. BUTTONS — Neomorphic Raised */
div[data-testid="stButton"] button {
    border-radius: 12px !important;
    font-size: 0.84rem !important; font-weight: 500 !important;
    background: #17172a !important;
    border: 1px solid rgba(124, 94, 245, 0.15) !important;
    color: #c4b5fd !important;
    padding: 0.5rem 1rem !important;
    box-shadow: 4px 4px 10px rgba(0,0,0,0.5), -2px -2px 6px rgba(255,255,255,0.025) !important;
    transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1) !important;
    text-align: left !important;
}
div[data-testid="stButton"] button:hover {
    background: #1f1f38 !important;
    border-color: rgba(124, 94, 245, 0.5) !important;
    color: #ede9fe !important;
    box-shadow: 6px 6px 14px rgba(0,0,0,0.6), -2px -2px 6px rgba(255,255,255,0.03),
                0 0 16px rgba(124, 94, 245, 0.25) !important;
    transform: translateY(-1px) !important;
}
div[data-testid="stButton"] button:active {
    box-shadow: inset 2px 2px 6px rgba(0,0,0,0.5), inset -1px -1px 3px rgba(255,255,255,0.03) !important;
    transform: translateY(0) !important;
}
/* Primary (New Chat / Index) */
div[data-testid="stButton"] button[kind="primary"] {
    background: linear-gradient(135deg, #5b3fd4 0%, #7c5ef5 100%) !important;
    border: 1px solid rgba(167, 139, 250, 0.3) !important;
    color: #ffffff !important;
    box-shadow: 4px 4px 12px rgba(0,0,0,0.5), 0 0 20px rgba(124, 94, 245, 0.3) !important;
}
div[data-testid="stButton"] button[kind="primary"]:hover {
    background: linear-gradient(135deg, #6d4fe6 0%, #8d6ef8 100%) !important;
    box-shadow: 4px 4px 16px rgba(0,0,0,0.6), 0 0 28px rgba(124, 94, 245, 0.45) !important;
}

/* 6. CHAT INPUT — Neomorphic Inset + Clean Bottom Bar */
[data-testid="stBottom"], .stBottom {
    background: linear-gradient(180deg, rgba(14,14,20,0) 0%, #0e0e14 28%) !important;
    padding-top: 0.75rem !important;
}
[data-testid="stBottom"] > div {
    background: transparent !important;
}
[data-testid="stChatInput"] {
    border-radius: 18px !important;
    background: #12121f !important;
    border: 1px solid rgba(124, 94, 245, 0.25) !important;
    box-shadow: inset 3px 3px 8px rgba(0,0,0,0.55), inset -2px -2px 5px rgba(255,255,255,0.025),
                0 8px 24px rgba(0,0,0,0.55) !important;
    transition: border-color 0.25s, box-shadow 0.25s !important;
}
[data-testid="stChatInput"]:focus-within {
    border-color: rgba(124, 94, 245, 0.6) !important;
    box-shadow: inset 3px 3px 8px rgba(0,0,0,0.55), inset -2px -2px 5px rgba(255,255,255,0.025),
                0 0 22px rgba(124, 94, 245, 0.25) !important;
}
[data-testid="stChatInput"] textarea { color: #e5e7eb !important; }
[data-testid="stChatInput"] textarea::placeholder { color: #64748b !important; }
[data-testid="stChatInput"] textarea:disabled { cursor: not-allowed !important; opacity: 0.5 !important; }

/* 7. CHAT MESSAGES */
[data-testid="stChatMessage"] {
    border-radius: 16px !important;
    padding: 0.9rem 1.1rem !important;
    margin-bottom: 0.8rem !important;
    border: 1px solid rgba(255,255,255,0.06) !important;
    background: #12121f !important;
    box-shadow: 4px 4px 12px rgba(0,0,0,0.45), -2px -2px 6px rgba(255,255,255,0.02) !important;
}

/* 8. FILE UPLOADER — Clean Neomorphic Dropzone */
[data-testid="stFileUploader"] { padding: 0 !important; margin: 0 !important; }
[data-testid="stFileUploader"] section {
    background: #12121f !important;
    border: 1px dashed rgba(124, 94, 245, 0.3) !important;
    border-radius: 12px !important;
    padding: 0.65rem 0.75rem !important;
    min-height: unset !important;
    box-shadow: inset 2px 2px 6px rgba(0,0,0,0.45) !important;
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 0.25rem !important;
}
[data-testid="stFileUploader"] section > div,
[data-testid="stFileUploaderDropzoneInstructions"] {
    text-align: center !important;
}
[data-testid="stFileUploader"] section small,
[data-testid="stFileUploaderDropzoneInstructions"] span:last-child {
    font-size: 0.68rem !important;
    color: #64748b !important;
}

/* 9. EXPANDER */
[data-testid="stExpander"] {
    background: #12121f !important;
    border: 1px solid rgba(124, 94, 245, 0.12) !important;
    border-radius: 12px !important;
    box-shadow: 3px 3px 8px rgba(0,0,0,0.4) !important;
}
[data-testid="stExpander"] summary { color: #a78bfa !important; }
[data-testid="stExpander"] summary:hover { color: #c4b5fd !important; }

/* 10. SCROLLBAR */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: #0e0e14; }
::-webkit-scrollbar-thumb { background: rgba(124, 94, 245, 0.3); border-radius: 999px; }
::-webkit-scrollbar-thumb:hover { background: rgba(124, 94, 245, 0.5); }

/* 11. COMPONENT CLASSES */

.neo-card {
    background: #12121f;
    border: 1px solid rgba(124, 94, 245, 0.14);
    border-radius: 14px;
    padding: 0.8rem 1rem;
    box-shadow: 5px 5px 12px rgba(0,0,0,0.5), -2px -2px 6px rgba(255,255,255,0.025);
    display: flex; align-items: flex-start; gap: 11px;
    transition: all 0.2s ease;
}
.neo-card:hover {
    border-color: rgba(124, 94, 245, 0.35);
    box-shadow: 6px 6px 16px rgba(0,0,0,0.6), -2px -2px 6px rgba(255,255,255,0.03),
                0 0 18px rgba(124, 94, 245, 0.14);
    transform: translateY(-2px);
}
.neo-card-icon {
    font-size: 1.2rem; line-height: 1;
    padding: 0.38rem;
    background: rgba(124, 94, 245, 0.12);
    border-radius: 10px;
    border: 1px solid rgba(124, 94, 245, 0.2);
    flex-shrink: 0;
}
.neo-card-title { font-size: 0.86rem; font-weight: 650; color: #ede9fe; margin-bottom: 0.15rem; }
.neo-card-desc { font-size: 0.75rem; color: #94a3b8; line-height: 1.35; }

.feature-grid {
    display: grid; grid-template-columns: repeat(2, 1fr); gap: 0.65rem;
    margin: 0 0 0.75rem 0;
}
@media (max-width: 640px) { .feature-grid { grid-template-columns: 1fr; } }

.hero-wrap { text-align: center; padding: 0.5rem 0 0.6rem 0; }
.hero-badge {
    display: inline-flex; align-items: center; gap: 5px;
    background: rgba(124, 94, 245, 0.12);
    border: 1px solid rgba(124, 94, 245, 0.28);
    border-radius: 999px; padding: 3px 12px;
    font-size: 0.67rem; font-weight: 700; letter-spacing: 0.08em;
    color: #c4b5fd; margin-bottom: 0.55rem;
    box-shadow: 0 0 12px rgba(124, 94, 245, 0.2);
}
.hero-title {
    font-size: 1.9rem; font-weight: 800; letter-spacing: -0.04em; line-height: 1.15;
    background: linear-gradient(135deg, #ffffff 25%, #c4b5fd 65%, #a78bfa 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 0.45rem;
}
.hero-sub {
    font-size: 0.87rem; color: #94a3b8; line-height: 1.5; max-width: 38rem;
    margin: 0 auto 0.25rem auto;
}
.hero-sub strong { color: #e2e8f0; }
@media (max-width: 768px) {
    .hero-title { font-size: 1.45rem; }
    .hero-sub { font-size: 0.8rem; }
}

.neo-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(124, 94, 245, 0.22), transparent);
    margin: 0.35rem 0;
}

.doc-pill {
    display: flex; align-items: center; justify-content: space-between;
    padding: 0.5rem 1.05rem;
    background: #12121f;
    border: 1px solid rgba(124, 94, 245, 0.18);
    border-radius: 999px;
    font-size: 0.82rem;
    box-shadow: 3px 3px 8px rgba(0,0,0,0.4), -2px -2px 5px rgba(255,255,255,0.02);
    margin-bottom: 0.65rem;
}
.doc-pill-left { display: flex; align-items: center; gap: 8px; }
.doc-pill-right { color: #34d399; font-size: 0.75rem; font-weight: 600;
                  text-shadow: 0 0 8px rgba(52,211,153,0.4); }

.sb-label {
    font-size: 0.68rem; font-weight: 700;
    text-transform: uppercase; letter-spacing: 0.08em;
    color: #94a3b8; margin-bottom: 0.15rem;
    padding-left: 0.1rem;
}

.hint-text {
    text-align: center; font-size: 0.8rem; color: #64748b;
    padding: 0.35rem 0;
}
</style>
"""

st.markdown(NEO_CSS, unsafe_allow_html=True)

api_key = get_api_key()


# ---------------------------------------------------------------------------
# Ingestion Helpers
# ---------------------------------------------------------------------------
def index_documents(files, key: str) -> bool:
    all_chunks = []
    all_metas = []
    doc_names = []
    pdf_store = {}

    with st.spinner("Indexing document text and tables into hybrid index..."):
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
        st.session_state.messages = []
        return True


def get_pdf_source(doc_name: str):
    """Returns PDF bytes from session store or local fallback path if present."""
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
    """Renders the Claim Evidence panel with on-demand visual PDF page highlighting."""
    with st.expander(f"Claim Evidence ({len(evidences)}) • {verification_mode}"):
        for ev_idx, ev in enumerate(evidences):
            c_type = ev.get("chunk_type", "text")
            ev_vmode = ev.get("verification_mode", verification_mode)
            score_str = f" • score {ev['support_score']:.2f}" if ev.get("support_score") is not None else ""
            doc_name = ev.get("document", "")
            page_num = ev.get("page", 1)
            st.markdown(
                f"**{ev.get('support_label', 'SUPPORTED')}** — "
                f"`[Document: {doc_name}, Page: {page_num}]` "
                f"*(type: {c_type} • {ev_vmode}{score_str})*"
            )
            st.markdown(f"> **Claim:** {ev.get('claim', '')}")
            st.caption(f"Evidence: {ev.get('evidence_text', '')[:320]}")

            show_page = st.toggle(
                "📄 View page evidence",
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
                            caption=f"{doc_name} — Page {page_num}",
                            use_container_width=True,
                        )
                    else:
                        st.warning(render_res["message"])
            st.divider()


def load_sample_document(key: str) -> bool:
    sample_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_docs", "attention_mechanism_study.pdf")
    if os.path.exists(sample_path):
        with open(sample_path, "rb") as f:
            import io
            buf = io.BytesIO(f.read())
            buf.name = "attention_mechanism_study.pdf"
            return index_documents([buf], key)
    return False


# ---------------------------------------------------------------------------
# Left Sidebar — Neomorphic Panel
# ---------------------------------------------------------------------------
use_reranker = True
with st.sidebar:
    # Brand
    st.markdown(
        """
        <div style='display:flex;align-items:center;gap:10px;
                    padding:0.3rem 0 0.9rem 0;padding-right:2.4rem;'>
            <div style='width:34px;height:34px;border-radius:10px;
                        background:linear-gradient(135deg,#5b3fd4,#7c5ef5);
                        display:flex;align-items:center;justify-content:center;
                        font-size:1.1rem;flex-shrink:0;
                        box-shadow:0 0 16px rgba(124,94,245,0.4),
                                   4px 4px 10px rgba(0,0,0,0.5);'>🎓</div>
            <div>
                <div style='font-weight:700;font-size:0.95rem;
                            color:#ede9fe;letter-spacing:-0.02em;line-height:1.2;'>
                    Academic AI</div>
                <div style='font-size:0.63rem;color:#7c5ef5;
                            font-weight:700;letter-spacing:0.08em;'>
                    GROUNDED RAG</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # New Chat
    if st.button("＋  New Chat", use_container_width=True, type="primary"):
        st.session_state.messages = []
        st.session_state.pending_prompt = None
        st.session_state.current_prompt = None
        st.session_state.is_generating = False
        st.rerun()

    st.markdown("<div class='neo-divider'></div>", unsafe_allow_html=True)

    # Documents
    st.markdown(
        "<div class='sb-label'>Documents & Papers</div>"
        "<div style='font-size:0.78rem;color:#94a3b8;line-height:1.4;margin-top:0.2rem;'>"
        "Load the sample paper or upload your own PDF:</div>",
        unsafe_allow_html=True,
    )

    if st.session_state.active_docs:
        doc_name = st.session_state.active_docs[0]
        short_name = doc_name[:26] + ("…" if len(doc_name) > 26 else "")
        st.markdown(
            f"""
            <div style='background:#12121f;border:1px solid rgba(124,94,245,0.22);
                        border-radius:12px;padding:0.7rem 0.85rem;
                        box-shadow:4px 4px 10px rgba(0,0,0,0.5),-2px -2px 5px rgba(255,255,255,0.02);'>
                <div style='font-size:0.82rem;font-weight:600;color:#ede9fe;
                            margin-bottom:0.25rem;word-break:break-all;'>📄 {short_name}</div>
                <div style='display:flex;align-items:center;justify-content:space-between;
                            font-size:0.72rem;color:#94a3b8;'>
                    <span>{len(st.session_state.chunks)} passages</span>
                    <span style='color:#34d399;font-weight:600;
                                 text-shadow:0 0 8px rgba(52,211,153,0.4);'>● Active</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.popover("📁 Switch / Upload PDF", use_container_width=True):
            switch_files = st.file_uploader(
                "Select PDF", type=["pdf"], accept_multiple_files=True, key="sidebar_switch_pdf"
            )
            if st.button("Index Paper", disabled=not switch_files, use_container_width=True, type="primary"):
                if index_documents(switch_files, api_key):
                    st.rerun()
    else:
        if st.button("📄  Load Sample Paper", use_container_width=True):
            if not api_key:
                st.error("Please configure your API key first.")
            else:
                if load_sample_document(api_key):
                    st.rerun()

        sidebar_upload = st.file_uploader(
            "Upload PDF",
            type=["pdf"],
            accept_multiple_files=True,
            key="sidebar_empty_upload",
            label_visibility="collapsed",
        )
        if sidebar_upload:
            if st.button("Index Uploaded PDF", type="primary", use_container_width=True):
                if index_documents(sidebar_upload, api_key):
                    st.rerun()

    # Recent queries
    if st.session_state.recent_queries:
        st.markdown("<div class='neo-divider'></div>", unsafe_allow_html=True)
        st.markdown("<div class='sb-label'>Recent Chats</div>", unsafe_allow_html=True)
        for q in reversed(st.session_state.recent_queries[-5:]):
            short_q = q[:26] + ("…" if len(q) > 26 else "")
            if st.button(f"💬  {short_q}", key=f"hist_{hash(q)}", use_container_width=True):
                st.session_state.pending_prompt = q
                st.rerun()

    st.markdown("<div class='neo-divider'></div>", unsafe_allow_html=True)

    # Settings
    with st.expander("⚙️  Settings"):
        use_reranker = st.toggle(
            "Use Reranker",
            value=True,
            help="Cross-Encoder reranking for higher precision. Falls back gracefully if unavailable.",
        )
        engine_label = "Cross-Encoder" if CROSS_ENCODER_AVAILABLE else "Lightweight Fallback"
        st.caption(f"Engine: `{engine_label}`")
        if st.button("🗑  Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.recent_queries = []
            st.session_state.pending_prompt = None
            st.session_state.current_prompt = None
            st.rerun()


# ---------------------------------------------------------------------------
# API Key Gate — Neomorphic
# ---------------------------------------------------------------------------
if not api_key:
    st.markdown(
        """
        <div style='text-align:center;padding:3rem 1rem 1.5rem 1rem;'>
            <div style='width:60px;height:60px;border-radius:16px;
                        background:linear-gradient(135deg,#5b3fd4,#7c5ef5);
                        display:inline-flex;align-items:center;justify-content:center;
                        font-size:1.8rem;margin-bottom:1.2rem;
                        box-shadow:0 0 28px rgba(124,94,245,0.4),
                                   8px 8px 20px rgba(0,0,0,0.6);'>🎓</div>
            <h1 style='font-size:1.9rem;font-weight:800;letter-spacing:-0.04em;
                        background:linear-gradient(135deg,#fff 30%,#c4b5fd 70%,#a78bfa);
                        -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                        margin-bottom:0.5rem;'>Academic AI</h1>
            <p style='color:#374151;font-size:0.9rem;max-width:28rem;margin:0 auto 2rem auto;'>
                Connect your free Gemini API key to activate grounded academic RAG
                with claim-level page citations.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.form("api_key_form"):
        key_input = st.text_input(
            "Gemini API Key", type="password", placeholder="Paste your AIzaSy… key here"
        )
        submitted = st.form_submit_button("Activate →", type="primary", use_container_width=True)
        if submitted and key_input.strip():
            save_api_key_to_env(key_input)
            st.rerun()
    st.markdown(
        "<p style='text-align:center;font-size:0.82rem;color:#374151;margin-top:0.8rem;'>"
        "Get a free key at "
        "<a href='https://aistudio.google.com' target='_blank' style='color:#a78bfa;'>aistudio.google.com</a>"
        " — takes 60 seconds, no card needed.</p>",
        unsafe_allow_html=True,
    )
    st.stop()


# ---------------------------------------------------------------------------
# Main Chat Area — Neomorphic
# ---------------------------------------------------------------------------

# Active doc pill
if st.session_state.active_docs:
    active_paper_name = st.session_state.active_docs[0]
    short_active = active_paper_name[:42] + ("…" if len(active_paper_name) > 42 else "")
    st.markdown(
        f"""
        <div class='doc-pill'>
            <div class='doc-pill-left'>
                <span style='font-size:0.95rem;'>📄</span>
                <span style='color:#e9d5ff;font-weight:600;font-size:0.82rem;'>{short_active}</span>
                <span style='color:#374151;font-size:0.75rem;'>{len(st.session_state.chunks)} passages</span>
            </div>
            <div class='doc-pill-right'>⬡ Grounded Mode</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Hero empty-state showcase
if not st.session_state.messages and not st.session_state.get("is_generating"):
    st.markdown(
        """
        <div class='hero-wrap'>
            <div class='hero-badge'>✦ NEXT-GEN SCIENTIFIC RAG</div>
            <h1 class='hero-title'>Grounded Academic Intelligence</h1>
            <p class='hero-sub'>
                Ask anything from your research papers with <strong>claim-level page citations</strong>,
                <strong>table-aware retrieval</strong>, and <strong>zero-hallucination guardrails</strong>.
            </p>
        </div>

        <div class='feature-grid'>
            <div class='neo-card'>
                <div class='neo-card-icon'>⚡</div>
                <div>
                    <div class='neo-card-title'>Hybrid RRF Retrieval</div>
                    <div class='neo-card-desc'>Dense semantic vectors fused with exact BM25 keyword matching via Reciprocal Rank Fusion.</div>
                </div>
            </div>
            <div class='neo-card'>
                <div class='neo-card-icon'>📊</div>
                <div>
                    <div class='neo-card-title'>Table-Aware Indexing</div>
                    <div class='neo-card-desc'>Extracts multi-column PDF tables into Markdown and makes them fully searchable.</div>
                </div>
            </div>
            <div class='neo-card'>
                <div class='neo-card-icon'>📌</div>
                <div>
                    <div class='neo-card-title'>Claim-Level Citations</div>
                    <div class='neo-card-desc'>Every fact verified and cited: <code style='color:#a78bfa;background:rgba(124,94,245,0.12);padding:1px 4px;border-radius:4px;'>[Doc, Page N]</code></div>
                </div>
            </div>
            <div class='neo-card'>
                <div class='neo-card-icon'>🛡️</div>
                <div>
                    <div class='neo-card-title'>Anti-Hallucination Cutoff</div>
                    <div class='neo-card-desc'>Cosine similarity threshold (0.38) forces honest abstention on unknowns.</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not st.session_state.chunks:
        st.markdown(
            "<div class='hint-text'>☜ Open the sidebar to load a sample paper or upload your PDF</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<div style='font-size:0.75rem;font-weight:700;text-transform:uppercase;"
            "letter-spacing:0.07em;color:#374151;margin:0.6rem 0 0.4rem 0;'>Try a question:</div>",
            unsafe_allow_html=True,
        )
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            if st.button("📐 Mathematical formulation of attention", use_container_width=True):
                st.session_state.pending_prompt = "What is the mathematical formulation of attention?"
                st.rerun()
            if st.button("📊 Summarize Table 1 benchmark results", use_container_width=True):
                st.session_state.pending_prompt = "Summarize the benchmark results and speedup in Table 1."
                st.rerun()
        with col_s2:
            if st.button("⚙️ Optimizer & training hyperparameters", use_container_width=True):
                st.session_state.pending_prompt = "What optimizer and hyperparameters were used for training?"
                st.rerun()
            if st.button("⚠️ Computational limitations of the model", use_container_width=True):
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
                st.caption(f"🛡️ {msg['abstention_reason']}")
            if msg.get("evidences"):
                v_mode = msg.get("verification_mode", "semantic")
                render_claim_evidence_panel(msg["evidences"], v_mode, f"hist_{msg_idx}")
            if msg.get("sources"):
                ret_mode_str = f" • {msg['retrieval_mode']}" if msg.get("retrieval_mode") else ""
                with st.expander(f"Verified Sources ({len(msg['sources'])}){ret_mode_str}"):
                    for text, meta, rrf_score, cos_score in msg["sources"]:
                        badge = " [Table]" if meta.get("chunk_type") == "table" else (" [Figure Caption]" if meta.get("chunk_type") == "figure_caption" else "")
                        st.markdown(f"**{meta['doc']}** (Page {meta['page']}){badge} — *Relevance: {cos_score:.2f}*")
                        st.caption(text[:300] + ("..." if len(text) > 300 else ""))
                        st.divider()
            if msg_idx == last_assistant_idx and (msg.get("audit_claims") is not None or msg.get("abstention_reason")):
                audit_payload = build_citation_audit_export(
                    question=msg.get("question", ""),
                    final_answer=msg.get("content", ""),
                    audit_claims=msg.get("audit_claims", msg.get("evidences", [])),
                    verification_mode=msg.get("verification_mode", "semantic_gemini"),
                    abstention_reason=msg.get("abstention_reason"),
                )
                st.download_button(
                    label="📥 Export Citation Audit (JSON)",
                    data=json.dumps(audit_payload, indent=2),
                    file_name="citation_audit_report.json",
                    mime="application/json",
                    key=f"export_audit_{msg_idx}",
                )


# ---------------------------------------------------------------------------
# Input Handling & Immediate Lockout while Generating
# ---------------------------------------------------------------------------
is_busy = st.session_state.get("is_generating", False)

submitted_text = None
if st.session_state.get("pending_prompt") and not is_busy:
    submitted_text = st.session_state.pending_prompt
    st.session_state.pending_prompt = None

typed_input = st.chat_input(
    "Assistant is researching…" if is_busy else "Ask a question about your documents…",
    disabled=is_busy,
)

if typed_input:
    if is_busy:
        st.stop()
    submitted_text = typed_input

if submitted_text and not is_busy:
    st.session_state.messages.append({"role": "user", "content": submitted_text})
    if submitted_text not in st.session_state.recent_queries:
        st.session_state.recent_queries.append(submitted_text)
    st.session_state.current_prompt = submitted_text
    st.session_state.is_generating = True
    st.rerun()


# ---------------------------------------------------------------------------
# Assistant Generation Engine
# ---------------------------------------------------------------------------
if st.session_state.get("is_generating") and st.session_state.get("current_prompt"):
    prompt_to_answer = st.session_state.current_prompt

    with st.chat_message("assistant"):
        sources = []
        retrieved_triples = []
        retrieval_mode = "Direct Response"

        # Hybrid Retrieval
        if st.session_state.chunks:
            with st.spinner("Searching documents & verifying citations…"):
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

        # Buffer streamed generation and verify claims BEFORE displaying any text
        with st.spinner("Generating and verifying claims..."):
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

            # Claim-level semantic citation verification & evidence extraction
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

        # Display only the verified final answer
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
            st.caption(f"🛡️ {abstention_reason}")

        if evidences and is_valid_answer:
            render_claim_evidence_panel(evidences, verification_mode, "live")

        if sources and is_valid_answer:
            with st.expander(f"Verified Sources ({len(sources)}) • {retrieval_mode}"):
                for text, meta, rrf_score, cos_score in sources:
                    badge = " [Table]" if meta.get("chunk_type") == "table" else (" [Figure Caption]" if meta.get("chunk_type") == "figure_caption" else "")
                    st.markdown(f"**{meta['doc']}** (Page {meta['page']}){badge} — *Relevance: {cos_score:.2f}*")
                    st.caption(text[:300] + ("..." if len(text) > 300 else ""))
                    st.divider()

        # Save assistant message (backward-compatible extension)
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

    # Reset generation locks
    st.session_state.current_prompt = None
    st.session_state.is_generating = False
    st.rerun()


# Auto-scroll & clean cloud badges
st.html(
    """
    <div id="chat-bottom-anchor"></div>
    <script>
    (function() {
        function scrollDown() {
            var el = document.getElementById('chat-bottom-anchor');
            if (el) el.scrollIntoView({ behavior: 'smooth', block: 'end' });
        }
        scrollDown();

        function removeCloudBadges() {
            var sels = ['#MainMenu','footer','[data-testid="stFooter"]','.stDeployButton',
                        '.stAppDeployButton','[data-testid="manage-app-button"]',
                        '[class*="viewerBadge"]','[class*="ViewerBadge"]','[class*="manageApp"]',
                        '[class*="ProfileButton"]','[class*="floatingButton"]','[class*="HostBadge"]'];
            var docs = [document];
            try { if (window.parent && window.parent.document !== document) docs.push(window.parent.document); } catch(e) {}
            docs.forEach(function(doc) {
                var oldBtn = doc.getElementById('neo-drawer-toggle');
                if (oldBtn) oldBtn.remove();
                sels.forEach(function(sel) {
                    try {
                        doc.querySelectorAll(sel).forEach(function(el) {
                            el.style.setProperty('display','none','important');
                            el.style.setProperty('visibility','hidden','important');
                        });
                    } catch(e) {}
                });
            });
        }
        removeCloudBadges();
        setInterval(removeCloudBadges, 1200);
    })();
    </script>
    """
)
