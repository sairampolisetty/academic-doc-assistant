"""
Academic Document Assistant.
A clean, unique ChatGPT & Gemini-inspired interface for academic research papers.
Features a dedicated left drawer for document management, an attractive application
showcase in the main area, and claim-level citation checking.
"""

import importlib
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
    chunk_academic_pages,
    embed_single_query,
    embed_texts_batched,
    extract_document_content,
    generate_grounded_answer,
    generate_grounded_answer_stream,
    hybrid_search,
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
    """Saves the key to .env file for permanent local use."""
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
# Page Configuration & Clean Obsidian Theme
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Academic Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* 1. Global Reset & Typography */
    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    }

    /* Total Elimination of Streamlit Header & Toolbar dead space */
    header[data-testid="stHeader"],
    .stAppHeader,
    [data-testid="stHeader"],
    [data-testid="stToolbar"],
    header {
        display: none !important;
        height: 0px !important;
        min-height: 0px !important;
        max-height: 0px !important;
        padding: 0 !important;
        margin: 0 !important;
        visibility: hidden !important;
        border: none !important;
    }

    /* Zero out all top padding on application root and main section */
    [data-testid="stAppViewContainer"],
    [data-testid="stAppViewContainer"] > section,
    [data-testid="stMain"],
    .stMain,
    section.stMain,
    #Main {
        padding-top: 0 !important;
        margin-top: 0 !important;
    }

    /* 2. Main Centered Chat Container - Strict Top Zeroing across all Streamlit versions */
    .stMainBlockContainer,
    [data-testid="stMainBlockContainer"],
    .block-container,
    [data-testid="stBlockContainer"],
    div.block-container,
    .stMain .block-container,
    section.stMain .block-container,
    .main .block-container {
        max-width: 52rem !important;
        margin-left: auto !important;
        margin-right: auto !important;
        margin-top: 0 !important;
        padding-top: 0.35rem !important;
        padding-bottom: 6.5rem !important;
    }

    @media (max-width: 768px) {
        .stMainBlockContainer,
        [data-testid="stMainBlockContainer"],
        .block-container,
        [data-testid="stBlockContainer"],
        div.block-container {
            padding-left: 0.65rem !important;
            padding-right: 0.65rem !important;
            padding-top: 0.25rem !important;
            padding-bottom: 6rem !important;
        }
    }

    /* Tighten vertical gaps between elements in Main area */
    [data-testid="stVerticalBlock"],
    [data-testid="stVerticalBlockBorderWrapper"],
    .stElementContainer {
        gap: 0.35rem !important;
        padding-top: 0 !important;
        margin-top: 0 !important;
    }

    /* 3. Hero Branding & Typography - Zero top gaps */
    .hero-badge {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        background: rgba(99, 102, 241, 0.12);
        border: 1px solid rgba(99, 102, 241, 0.25);
        border-radius: 9999px;
        padding: 2px 9px;
        font-size: 0.7rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        color: #a5b4fc;
        margin-top: 0 !important;
        margin-bottom: 0.2rem !important;
    }
    .hero-title,
    h1.hero-title,
    h1 {
        font-size: 1.85rem !important;
        font-weight: 800 !important;
        letter-spacing: -0.03em !important;
        line-height: 1.15 !important;
        background: linear-gradient(135deg, #ffffff 40%, #94a3b8 100%) !important;
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
        margin-top: 0.1rem !important;
        margin-bottom: 0.25rem !important;
        padding: 0 !important;
    }
    .hero-sub {
        font-size: 0.86rem;
        color: #94a3b8;
        line-height: 1.35;
        max-width: 36rem;
        margin: 0 auto 0.65rem auto !important;
        padding: 0 !important;
    }

    @media (max-width: 768px) {
        .hero-title, h1.hero-title, h1 { font-size: 1.45rem !important; }
        .hero-sub { font-size: 0.8rem; margin-bottom: 0.5rem !important; }
    }

    /* 4. Showcase Feature Cards Grid (Compact & Proportional) */
    .feature-grid {
        display: grid;
        grid-template-columns: repeat(2, 1fr);
        gap: 0.45rem;
        margin-bottom: 0.6rem;
    }
    @media (max-width: 640px) {
        .feature-grid {
            grid-template-columns: 1fr;
            gap: 0.35rem;
        }
    }
    .feature-card {
        background: rgba(255, 255, 255, 0.025);
        border: 1px solid rgba(255, 255, 255, 0.07);
        border-radius: 9px;
        padding: 0.5rem 0.75rem;
        transition: all 0.15s ease;
        text-align: left;
        display: flex;
        align-items: center;
        gap: 9px;
    }
    .feature-card:hover {
        background: rgba(255, 255, 255, 0.04);
        border-color: rgba(99, 102, 241, 0.35);
    }
    .feature-icon {
        font-size: 1.15rem;
        line-height: 1;
        flex-shrink: 0;
    }
    .feature-heading {
        font-size: 0.82rem;
        font-weight: 600;
        color: #f3f4f6;
        margin-bottom: 0.1rem;
    }
    .feature-desc {
        font-size: 0.71rem;
        color: #9ca3af;
        line-height: 1.25;
    }

    /* 5. Custom Button Styling */
    div[data-testid="stButton"] button {
        border-radius: 10px !important;
        font-size: 0.85rem !important;
        font-weight: 500 !important;
        border: 1px solid rgba(255, 255, 255, 0.09) !important;
        background: rgba(255, 255, 255, 0.04) !important;
        color: #e5e7eb !important;
        padding: 0.42rem 0.85rem !important;
        transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1) !important;
    }
    div[data-testid="stButton"] button:hover {
        background: rgba(255, 255, 255, 0.08) !important;
        border-color: rgba(99, 102, 241, 0.4) !important;
        color: #ffffff !important;
        transform: translateY(-1px) !important;
    }

    /* 6. Sidebar Drawer Styling - Absolute Zero Top Gap */
    [data-testid="stSidebar"],
    section[data-testid="stSidebar"],
    .stSidebar {
        background-color: #17181c !important;
        border-right: 1px solid rgba(255, 255, 255, 0.08) !important;
        padding-top: 0 !important;
        margin-top: 0 !important;
    }

    /* Take stSidebarHeader out of document flow so it adds ZERO vertical space */
    [data-testid="stSidebarHeader"],
    .stSidebarHeader {
        position: absolute !important;
        top: 0.45rem !important;
        right: 0.55rem !important;
        height: auto !important;
        min-height: 0px !important;
        width: auto !important;
        padding: 0 !important;
        margin: 0 !important;
        margin-bottom: 0 !important;
        z-index: 100 !important;
        background: transparent !important;
    }

    [data-testid="stSidebarCollapseButton"] {
        margin: 0 !important;
        padding: 0 !important;
    }

    [data-testid="stSidebarCollapseButton"] button {
        height: 1.7rem !important;
        width: 1.7rem !important;
        padding: 0 !important;
        margin: 0 !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        background: rgba(255, 255, 255, 0.04) !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        border-radius: 6px !important;
    }

    /* Compact Sidebar Content starting at the very top */
    [data-testid="stSidebarContent"],
    .stSidebarContent {
        padding-top: 0.45rem !important;
        padding-left: 0.65rem !important;
        padding-right: 0.65rem !important;
        margin-top: 0 !important;
    }

    [data-testid="stSidebarUserContent"],
    [data-testid="stSidebarContent"] > div:last-child {
        padding-top: 0 !important;
        margin-top: 0 !important;
    }

    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
        gap: 0.35rem !important;
        padding-top: 0 !important;
        margin-top: 0 !important;
    }

    /* Compact File Uploader in Sidebar */
    [data-testid="stFileUploader"] {
        padding: 0 !important;
        margin-bottom: 0.35rem !important;
    }
    [data-testid="stFileUploader"] section {
        padding: 0.35rem 0.6rem !important;
        min-height: unset !important;
        border-radius: 8px !important;
    }
    [data-testid="stFileUploader"] section small {
        display: none !important;
    }

    /* Sidebar native toggle button */
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="collapsedControl"] {
        display: flex !important;
        visibility: visible !important;
        opacity: 1 !important;
        position: fixed !important;
        top: 0.6rem !important;
        left: 0.6rem !important;
        z-index: 999999 !important;
        background: #1e1f28 !important;
        border: 1px solid rgba(99, 102, 241, 0.4) !important;
        border-radius: 10px !important;
        padding: 5px 9px !important;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.45) !important;
        transition: all 0.2s ease-in-out !important;
    }
    [data-testid="stSidebarCollapsedControl"]:hover,
    [data-testid="collapsedControl"]:hover {
        background: #2b2c3a !important;
        border-color: #818cf8 !important;
    }
    [data-testid="stSidebarCollapsedControl"] svg,
    [data-testid="collapsedControl"] svg {
        fill: #e5e7eb !important;
        stroke: #e5e7eb !important;
    }

    /* 7. Bottom Chat Input (Floating Pill) */
    [data-testid="stChatInput"] {
        border-radius: 28px !important;
        background: #1e1f24 !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
        box-shadow: 0 6px 24px rgba(0, 0, 0, 0.45) !important;
        transition: border-color 0.2s, box-shadow 0.2s !important;
    }
    [data-testid="stChatInput"]:focus-within {
        border-color: #818cf8 !important;
        box-shadow: 0 0 0 2px rgba(129, 140, 248, 0.2) !important;
    }
    [data-testid="stChatInput"] textarea:disabled {
        cursor: not-allowed !important;
        opacity: 0.55 !important;
    }

    /* 8. Hide Streamlit Chrome (Only deploy button and three dots menu) */
    #MainMenu { visibility: hidden !important; display: none !important; }
    footer, [data-testid="stFooter"] { visibility: hidden !important; display: none !important; }
    .stDeployButton, .stAppDeployButton { display: none !important; }
    .viewerBadge_container__1QSob,
    [class*="viewerBadge"],
    [data-testid="manage-app-button"],
    #manage-app-button,
    div[class*="ProfileButton"],
    div[class*="floatingButton"],
    [data-testid="stStatusWidget"] {
        display: none !important;
        visibility: hidden !important;
    }

    /* 9. Message Bubble Refinements */
    [data-testid="stChatMessage"] {
        padding: 0.85rem 1rem !important;
        margin-bottom: 0.9rem !important;
        border-radius: 14px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

api_key = get_api_key()


# ---------------------------------------------------------------------------
# Ingestion Helpers
# ---------------------------------------------------------------------------
def index_documents(files, key: str) -> bool:
    all_chunks = []
    all_metas = []
    doc_names = []

    with st.spinner("Indexing document text and tables into hybrid index..."):
        for i, f in enumerate(files):
            name = getattr(f, "name", f"document_{i+1}.pdf")
            doc_names.append(name)
            try:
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
        st.session_state.messages = []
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


# ---------------------------------------------------------------------------
# Left Sidebar Drawer (Full Document & Session Management)
# ---------------------------------------------------------------------------
use_reranker = True
with st.sidebar:
    # App Logo and Title
    st.markdown(
        """
        <div style='display: flex; align-items: center; gap: 9px; margin-top: 0; padding-top: 0; margin-bottom: 0.5rem; padding-right: 2.2rem;'>
            <div style='background: linear-gradient(135deg, #4f46e5, #7c3aed); border-radius: 8px; width: 28px; height: 28px; display: flex; align-items: center; justify-content: center; font-size: 1rem; box-shadow: 0 4px 10px rgba(79, 70, 229, 0.35); flex-shrink: 0;'>🎓</div>
            <div>
                <div style='font-weight: 700; font-size: 0.92rem; color: #f3f4f6; letter-spacing: -0.02em; line-height: 1.15;'>Academic AI</div>
                <div style='font-size: 0.65rem; color: #a5b4fc; font-weight: 600; letter-spacing: 0.04em;'>GROUNDED RAG ASSISTANT</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ➕ New Chat Button
    if st.button("➕ New Chat", use_container_width=True, type="primary"):
        st.session_state.messages = []
        st.session_state.pending_prompt = None
        st.session_state.current_prompt = None
        st.session_state.is_generating = False
        st.rerun()

    st.markdown("<div style='height: 1px; background: rgba(255,255,255,0.08); margin: 0.6rem 0;'></div>", unsafe_allow_html=True)

    # Document Upload & Management Section
    st.markdown("<div style='font-size: 0.75rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; color: #9ca3af; margin-bottom: 0.4rem;'>Documents & Papers</div>", unsafe_allow_html=True)

    if st.session_state.active_docs:
        doc_name = st.session_state.active_docs[0]
        st.markdown(
            f"""
            <div style='background: rgba(255, 255, 255, 0.04); border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 8px; padding: 0.6rem 0.75rem; margin-bottom: 0.5rem;'>
                <div style='font-size: 0.84rem; font-weight: 600; color: #f3f4f6; margin-bottom: 0.15rem; word-break: break-all;'>📄 {doc_name}</div>
                <div style='display: flex; align-items: center; justify-content: space-between; font-size: 0.72rem; color: #9ca3af;'>
                    <span>{len(st.session_state.chunks)} passages</span>
                    <span style='color: #34d399; font-weight: 600;'>● Active</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.popover("📁 Upload / Switch PDF", use_container_width=True):
            switch_files = st.file_uploader("Select PDF file", type=["pdf"], accept_multiple_files=True, key="sidebar_switch_pdf")
            if st.button("Index Paper", disabled=not switch_files, use_container_width=True, type="primary"):
                if index_documents(switch_files, api_key):
                    st.rerun()
    else:
        st.markdown(
            """
            <div style='font-size: 0.8rem; color: #9ca3af; margin-bottom: 0.5rem;'>
                Upload your research paper or try the built-in landmark paper:
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("📄 Load Sample Research Paper", use_container_width=True):
            if not api_key:
                st.error("Please configure API key first.")
            else:
                if load_sample_document(api_key):
                    st.rerun()

        sidebar_upload = st.file_uploader(
            "Upload your PDF",
            type=["pdf"],
            accept_multiple_files=True,
            key="sidebar_empty_upload",
            label_visibility="collapsed",
        )
        if sidebar_upload:
            if st.button("Index Uploaded PDF", type="primary", use_container_width=True):
                if index_documents(sidebar_upload, api_key):
                    st.rerun()

    # Recent Inquiries (ChatGPT Sidebar History)
    if st.session_state.recent_queries:
        st.markdown("<div style='height: 1px; background: rgba(255,255,255,0.08); margin: 0.6rem 0;'></div>", unsafe_allow_html=True)
        st.markdown("<div style='font-size: 0.75rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; color: #9ca3af; margin-bottom: 0.4rem;'>Recent Inquiries</div>", unsafe_allow_html=True)
        for q in reversed(st.session_state.recent_queries[-5:]):
            short_q = q[:28] + ("..." if len(q) > 28 else "")
            if st.button(f"💬 {short_q}", key=f"hist_{hash(q)}", use_container_width=True):
                st.session_state.pending_prompt = q
                st.rerun()

    st.markdown("<div style='height: 1px; background: rgba(255,255,255,0.08); margin: 0.6rem 0;'></div>", unsafe_allow_html=True)

    # Settings
    with st.expander("⚙️ Retrieval Settings"):
        use_reranker = st.toggle(
            "Use reranker",
            value=True,
            help="Applies candidate reranking for higher precision. Uses sentence-transformers Cross-Encoder if available, otherwise lightweight fallback.",
        )
        engine_label = "Cross-Encoder (sentence-transformers)" if CROSS_ENCODER_AVAILABLE else "Lightweight Reranker Fallback"
        st.caption(f"Active engine: `{engine_label}`")
        if st.button("🗑️ Clear chat history", use_container_width=True):
            st.session_state.messages = []
            st.session_state.recent_queries = []
            st.session_state.pending_prompt = None
            st.session_state.current_prompt = None
            st.rerun()


# ---------------------------------------------------------------------------
# API Key Gate
# ---------------------------------------------------------------------------
if not api_key:
    st.markdown(
        """
        <div style='text-align: center; margin-top: 3.5rem; margin-bottom: 2rem;'>
            <div style='font-size: 2.2rem; margin-bottom: 0.5rem;'>🎓</div>
            <h1 class='hero-title'>Academic Assistant</h1>
            <p class='hero-sub'>Connect your free Google Gemini API key to activate grounded RAG.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.form("api_key_form"):
        key_input = st.text_input("Gemini API Key", type="password", placeholder="AIzaSy... or AQ...")
        submitted = st.form_submit_button("Save and Continue", type="primary", use_container_width=True)
        if submitted and key_input.strip():
            save_api_key_to_env(key_input)
            st.rerun()

    st.markdown(
        "<p style='text-align: center; font-size: 0.85rem; color: #9ca3af;'>"
        "Need a key? Generate one 100% free at <a href='https://aistudio.google.com' target='_blank' style='color:#60a5fa;'>aistudio.google.com</a> (takes 1 minute, no card required)."
        "</p>",
        unsafe_allow_html=True,
    )
    st.stop()


# ---------------------------------------------------------------------------
# Main Chat Area
# ---------------------------------------------------------------------------

# Top Paper Pill when active
if st.session_state.active_docs:
    active_paper_name = st.session_state.active_docs[0]
    st.markdown(
        f"""
        <div style='display: flex; align-items: center; justify-content: space-between; padding: 0.45rem 1rem; background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.08); border-radius: 9999px; margin-bottom: 1.5rem; font-size: 0.82rem;'>
            <span style='color: #d1d5db; display: flex; align-items: center; gap: 8px;'>
                <span>📄</span> <strong>{active_paper_name}</strong>
                <span style='color: #6b7280;'>•</span>
                <span style='color: #9ca3af;'>{len(st.session_state.chunks)} passages indexed</span>
            </span>
            <span style='color: #34d399; font-size: 0.78rem; font-weight: 600;'>● Grounded Mode</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Attractive Showcase Empty State (What the application is about)
if not st.session_state.messages and not st.session_state.get("is_generating"):
    st.markdown(
        """
        <div style='text-align: center; margin: 0; padding: 0 0 0.2rem 0;'>
            <div class='hero-badge'>
                <span>✨</span> NEXT-GENERATION SCIENTIFIC RAG
            </div>
            <h1 class='hero-title'>Grounded Academic Intelligence</h1>
            <p class='hero-sub'>
                A research-grade conversational AI assistant designed for scientific papers and textbooks with <strong>strict zero-hallucination guardrails</strong> and <strong>claim-level page citations</strong>.
            </p>
        </div>

        <div class='feature-grid'>
            <div class='feature-card'>
                <div class='feature-icon'>⚡</div>
                <div>
                    <div class='feature-heading'>Hybrid RRF Retrieval</div>
                    <div class='feature-desc'>Combines high-dimensional semantic vectors with exact BM25 Okapi keywords.</div>
                </div>
            </div>
            <div class='feature-card'>
                <div class='feature-icon'>📊</div>
                <div>
                    <div class='feature-heading'>Vector Table Extraction</div>
                    <div class='feature-desc'>Extracts multi-column PDF tables page-by-page into searchable Markdown.</div>
                </div>
            </div>
            <div class='feature-card'>
                <div class='feature-icon'>📌</div>
                <div>
                    <div class='feature-heading'>Claim-Level Citations</div>
                    <div class='feature-desc'>Every assertion is strictly verified with exact coordinates: <code>[Doc, Page]</code>.</div>
                </div>
            </div>
            <div class='feature-card'>
                <div class='feature-icon'>🛡️</div>
                <div>
                    <div class='feature-heading'>Anti-Hallucination Cutoff</div>
                    <div class='feature-desc'>Cosine similarity cutoff (&lt; 0.38) ensures reliable abstention on unknowns.</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not st.session_state.chunks:
        st.markdown(
            "<div style='text-align: center; font-size: 0.78rem; color: #64748b; margin: 0.35rem 0;'>👈 Open menu to load sample research paper or upload a PDF to begin</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown("<div style='font-size: 0.8rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; color: #9ca3af; margin-bottom: 0.5rem;'>Try asking a research question:</div>", unsafe_allow_html=True)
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
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources") and msg["role"] == "assistant":
            ret_mode_str = f" • {msg['retrieval_mode']}" if msg.get("retrieval_mode") else ""
            with st.expander(f"Verified Sources ({len(msg['sources'])}){ret_mode_str}"):
                for text, meta, rrf_score, cos_score in msg["sources"]:
                    badge = " [Table]" if meta.get("chunk_type") == "table" else (" [Figure Caption]" if meta.get("chunk_type") == "figure_caption" else "")
                    st.markdown(f"**{meta['doc']}** (Page {meta['page']}){badge} — *Relevance: {cos_score:.2f}*")
                    st.caption(text[:300] + ("..." if len(text) > 300 else ""))
                    st.divider()


# ---------------------------------------------------------------------------
# Input Handling & Immediate Lockout while Generating
# ---------------------------------------------------------------------------
is_busy = st.session_state.get("is_generating", False)

# Catch pending suggestion click
submitted_text = None
if st.session_state.get("pending_prompt") and not is_busy:
    submitted_text = st.session_state.pending_prompt
    st.session_state.pending_prompt = None

# Chat input bar: strictly disabled on client whenever is_busy is True
typed_input = st.chat_input(
    "Assistant is researching..." if is_busy else "Ask a question about your documents...",
    disabled=is_busy,
)

if typed_input:
    if is_busy:
        st.stop()
    submitted_text = typed_input

# State transition: lock input immediately and trigger generation frame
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
            with st.spinner("Searching documents & verifying citations..."):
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

        # Stream generation
        try:
            stream = generate_grounded_answer_stream(
                query=prompt_to_answer,
                retrieved_chunks=retrieved_triples,
                api_key=api_key,
                chat_history=st.session_state.messages[:-1],
                active_docs=st.session_state.active_docs,
            )
            raw_answer = st.write_stream(stream)
        except Exception:
            raw_answer = generate_grounded_answer(
                query=prompt_to_answer,
                retrieved_chunks=retrieved_triples,
                api_key=api_key,
                chat_history=st.session_state.messages[:-1],
                active_docs=st.session_state.active_docs,
            )
            st.markdown(raw_answer)

        if not raw_answer or not isinstance(raw_answer, str):
            raw_answer = IDONTKNOW

        # Claim-level citation verification & filtering
        final_answer = raw_answer
        if retrieved_triples and not raw_answer.startswith(IDONTKNOW):
            verified_answer, is_grounded, cit_stats = verify_and_filter_citations(
                raw_answer, retrieved_triples, st.session_state.active_docs
            )
            final_answer = verified_answer

        is_valid_answer = not final_answer.startswith(IDONTKNOW)
        if sources and is_valid_answer:
            with st.expander(f"Verified Sources ({len(sources)}) • {retrieval_mode}"):
                for text, meta, rrf_score, cos_score in sources:
                    badge = " [Table]" if meta.get("chunk_type") == "table" else (" [Figure Caption]" if meta.get("chunk_type") == "figure_caption" else "")
                    st.markdown(f"**{meta['doc']}** (Page {meta['page']}){badge} — *Relevance: {cos_score:.2f}*")
                    st.caption(text[:300] + ("..." if len(text) > 300 else ""))
                    st.divider()

        # Save assistant message
        st.session_state.messages.append({
            "role": "assistant",
            "content": final_answer,
            "sources": sources if is_valid_answer else [],
            "retrieval_mode": retrieval_mode,
        })

    # Reset generation locks
    st.session_state.current_prompt = None
    st.session_state.is_generating = False
    st.rerun()


# Auto-scroll anchor, auto-expand drawer on desktop, & safe badge cleanup
st.html(
    """
    <div id="chat-bottom-anchor"></div>
    <script>
    (function() {
        function scrollDown() {
            var el = document.getElementById('chat-bottom-anchor');
            if (el) {
                el.scrollIntoView({ behavior: 'smooth', block: 'end' });
            }
        }
        scrollDown();

        // Helper to get parent Streamlit document
        function getParentDoc() {
            try {
                if (window.parent && window.parent.document && window.parent.document !== document) {
                    return window.parent.document;
                }
            } catch(e) {}
            return document;
        }

        // Auto-expand left drawer / sidebar if currently collapsed
        function ensureDrawerOpen() {
            var pDoc = getParentDoc();
            var sidebar = pDoc.querySelector('[data-testid="stSidebar"]');
            var isCollapsed = !sidebar || sidebar.getAttribute('aria-expanded') === 'false' || sidebar.clientWidth < 50;
            if (isCollapsed) {
                var expandBtn = pDoc.querySelector('[data-testid="stSidebarCollapsedControl"] button') ||
                                pDoc.querySelector('[data-testid="stSidebarCollapsedControl"]') ||
                                pDoc.querySelector('button[aria-label="Open sidebar"]') ||
                                pDoc.querySelector('[data-testid="collapsedControl"]');
                if (expandBtn) {
                    expandBtn.click();
                }
            }
        }
        setTimeout(ensureDrawerOpen, 100);
        setTimeout(ensureDrawerOpen, 350);
        setTimeout(ensureDrawerOpen, 800);

        // Inject permanent high-visibility floating toggle button into parent window
        function injectDrawerButton() {
            var pDoc = getParentDoc();
            if (pDoc.getElementById('custom-floating-drawer-toggle')) return;

            var btn = pDoc.createElement('button');
            btn.id = 'custom-floating-drawer-toggle';
            btn.innerHTML = '<span style="font-size:1.1rem; line-height:1;">☰</span> <span style="font-weight:600; font-size:0.84rem; letter-spacing:0.02em;">Menu &amp; Papers</span>';
            btn.style.cssText = [
                'position: fixed !important',
                'top: 10px !important',
                'left: 14px !important',
                'z-index: 9999999 !important',
                'display: flex !important',
                'align-items: center !important',
                'gap: 8px !important',
                'background: #1e1f2b !important',
                'color: #f3f4f6 !important',
                'border: 1px solid rgba(99, 102, 241, 0.45) !important',
                'border-radius: 9999px !important',
                'padding: 7px 16px !important',
                'cursor: pointer !important',
                'box-shadow: 0 4px 16px rgba(0, 0, 0, 0.45) !important',
                'font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important',
                'transition: all 0.2s ease-in-out !important'
            ].join(';');

            btn.onmouseover = function() {
                btn.style.background = '#2e3044';
                btn.style.borderColor = '#818cf8';
                btn.style.transform = 'translateY(-1px)';
            };
            btn.onmouseout = function() {
                btn.style.background = '#1e1f2b';
                btn.style.borderColor = 'rgba(99, 102, 241, 0.45)';
                btn.style.transform = 'none';
            };

            btn.onclick = function() {
                var collapseBtn = pDoc.querySelector('[data-testid="stSidebarCollapseButton"] button') ||
                                  pDoc.querySelector('[data-testid="stSidebarCollapseButton"]') ||
                                  pDoc.querySelector('button[aria-label="Close sidebar"]');
                var expandBtn = pDoc.querySelector('[data-testid="stSidebarCollapsedControl"] button') ||
                                pDoc.querySelector('[data-testid="stSidebarCollapsedControl"]') ||
                                pDoc.querySelector('button[aria-label="Open sidebar"]') ||
                                pDoc.querySelector('[data-testid="collapsedControl"]');

                var sidebar = pDoc.querySelector('[data-testid="stSidebar"]');
                var isOpen = sidebar && sidebar.getAttribute('aria-expanded') === 'true' && sidebar.clientWidth > 50;

                if (isOpen && collapseBtn) {
                    collapseBtn.click();
                } else if (expandBtn) {
                    expandBtn.click();
                } else if (collapseBtn) {
                    collapseBtn.click();
                }
            };

            pDoc.body.appendChild(btn);

            // Hide toggle button when sidebar is already open
            function syncVisibility() {
                var s = pDoc.querySelector('[data-testid="stSidebar"]');
                var open = s && s.getAttribute('aria-expanded') === 'true' && s.clientWidth > 50;
                btn.style.setProperty('display', open ? 'none' : 'flex', 'important');
            }
            syncVisibility();
            setInterval(syncVisibility, 250);
        }
        setTimeout(injectDrawerButton, 100);
        setTimeout(injectDrawerButton, 500);

        function removeCloudBadges() {
            var selectors = [
                '#MainMenu',
                'footer',
                '[data-testid="stFooter"]',
                '.stDeployButton',
                '.stAppDeployButton',
                '[data-testid="manage-app-button"]',
                '#manage-app-button',
                '[class*="viewerBadge"]',
                '[class*="ViewerBadge"]',
                '[class*="manageApp"]',
                '[class*="ProfileButton"]',
                '[class*="floatingButton"]',
                '[class*="HostBadge"]'
            ];
            var docs = [document];
            try {
                if (window.parent && window.parent.document && window.parent.document !== document) {
                    docs.push(window.parent.document);
                }
            } catch(e) {}
            try {
                if (window.top && window.top.document && !docs.includes(window.top.document)) {
                    docs.push(window.top.document);
                }
            } catch(e) {}

            docs.forEach(function(doc) {
                selectors.forEach(function(sel) {
                    try {
                        var elements = doc.querySelectorAll(sel);
                        elements.forEach(function(el) {
                            el.style.setProperty('display', 'none', 'important');
                            el.style.setProperty('visibility', 'hidden', 'important');
                        });
                    } catch(e) {}
                });
            });
        }
        removeCloudBadges();
        setInterval(removeCloudBadges, 1000);
    })();
    </script>
    """
)
