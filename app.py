"""
Academic Document Assistant.
A clean, minimal, ChatGPT-like interface for research papers and documents.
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
        "pending_prompt": None,
        "current_prompt": None,
        "is_generating": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_state()

# ---------------------------------------------------------------------------
# Page Configuration & Clean ChatGPT-Style Layout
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
    /* 1. Center chat container like ChatGPT */
    .main .block-container {
        max-width: 48rem;
        margin: 0 auto;
        padding-top: 1.75rem;
        padding-bottom: 7rem;
    }

    /* 2. Sleek typography & buttons */
    h1, h2, h3 {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        letter-spacing: -0.02em;
        font-weight: 600;
    }
    .stButton button {
        border-radius: 8px;
        transition: all 0.15s ease-in-out;
    }

    /* 3. Hide deploy button, three dots menu, and footer WITHOUT breaking sidebar controls */
    #MainMenu { visibility: hidden !important; display: none !important; }
    footer, [data-testid="stFooter"] { visibility: hidden !important; display: none !important; }
    .stDeployButton, .stAppDeployButton { display: none !important; }
    [data-testid="stToolbar"] { display: none !important; }

    /* 4. Hide Streamlit Cloud viewer toolbar & badges */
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

    /* 5. Input disabled state styling */
    [data-testid="stChatInput"] textarea:disabled {
        cursor: not-allowed !important;
        opacity: 0.6 !important;
    }
    [data-testid="stChatInput"] button:disabled {
        cursor: not-allowed !important;
        pointer-events: none !important;
        opacity: 0.4 !important;
    }

    /* 6. Prompt suggestion cards */
    .prompt-card {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.09);
        border-radius: 10px;
        padding: 0.9rem 1rem;
        color: #d1d5db;
        font-size: 0.88rem;
        margin-bottom: 0.75rem;
        transition: border 0.2s, background 0.2s;
    }
    .prompt-card:hover {
        background: rgba(255, 255, 255, 0.07);
        border-color: rgba(255, 255, 255, 0.2);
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

    with st.spinner("Indexing documents..."):
        for i, f in enumerate(files):
            name = getattr(f, "name", f"document_{i+1}.pdf")
            doc_names.append(name)
            try:
                pages, tables = extract_document_content(f)
            except Exception as e:
                st.error(f"Failed to read {name}: {e}")
                continue

            if not pages:
                st.warning(f"No readable text in {name}. It might be a scanned image.")
                continue

            chunks, metas = chunk_academic_pages(name, pages, tables=tables, chunk_size=800, overlap=120)
            all_chunks.extend(chunks)
            all_metas.extend(metas)

        if not all_chunks:
            st.error("No extractable text found in uploaded files.")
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
# Clean ChatGPT-Style Sidebar
# ---------------------------------------------------------------------------
use_reranker = True
with st.sidebar:
    st.markdown("<h3 style='margin-bottom:0;'>🎓 Academic Assistant</h3>", unsafe_allow_html=True)
    st.caption("Document-grounded research partner")

    # + New Chat button
    if st.button("➕ New Chat", use_container_width=True, type="primary"):
        st.session_state.messages = []
        st.session_state.pending_prompt = None
        st.session_state.current_prompt = None
        st.session_state.is_generating = False
        st.rerun()

    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)
    st.divider()

    # Document management
    st.markdown("**Documents**")
    if st.session_state.active_docs:
        for doc in st.session_state.active_docs:
            st.markdown(
                f"<div style='background: rgba(255,255,255,0.05); padding: 0.5rem 0.75rem; "
                f"border-radius: 6px; font-size: 0.85rem; margin-bottom: 0.5rem; word-break: break-all;'>"
                f"📄 {doc}<br><span style='font-size:0.75rem; color:#888;'>{len(st.session_state.chunks)} passages</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

        with st.popover("Upload another PDF"):
            new_files = st.file_uploader("Select PDF", type=["pdf"], accept_multiple_files=True, key="sidebar_new_files")
            if st.button("Process & Replace", disabled=not new_files, use_container_width=True):
                if index_documents(new_files, api_key):
                    st.rerun()
    else:
        st.caption("No document loaded yet.")
        if st.button("📄 Load sample paper", use_container_width=True):
            if not api_key:
                st.error("Please configure API key first.")
            else:
                if load_sample_document(api_key):
                    st.rerun()

        sidebar_upload = st.file_uploader(
            "Upload your own PDF",
            type=["pdf"],
            accept_multiple_files=True,
            key="sidebar_initial_upload",
            label_visibility="collapsed",
        )
        if sidebar_upload:
            if st.button("Process document", type="primary", use_container_width=True):
                if index_documents(sidebar_upload, api_key):
                    st.rerun()

    st.divider()

    # Minimal Settings
    with st.expander("⚙️ Settings"):
        use_reranker = st.toggle(
            "Use deep reranker",
            value=True,
            help="Apply Cross-Encoder reranking to hybrid retrieval candidates for higher accuracy",
        )
        if st.button("🗑️ Clear conversation", use_container_width=True):
            st.session_state.messages = []
            st.session_state.pending_prompt = None
            st.session_state.current_prompt = None
            st.rerun()


# ---------------------------------------------------------------------------
# API Key Gate (If not configured)
# ---------------------------------------------------------------------------
if not api_key:
    st.markdown(
        """
        <div style='text-align: center; margin-top: 3rem; margin-bottom: 2rem;'>
            <h1>🎓 Academic Assistant</h1>
            <p style='color: #888;'>Connect your free Google Gemini API key to start researching.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.form("api_key_form"):
        key_input = st.text_input("Gemini API Key", type="password", placeholder="Paste your API key here (AIzaSy... or AQ...)")
        submitted = st.form_submit_button("Save and Continue", type="primary", use_container_width=True)
        if submitted and key_input.strip():
            save_api_key_to_env(key_input)
            st.rerun()

    st.markdown(
        "<p style='text-align: center; font-size: 0.85rem; color: #888;'>"
        "Need a free key? Get one in 1 minute at <a href='https://aistudio.google.com' target='_blank'>aistudio.google.com</a> (100% free, no credit card required)."
        "</p>",
        unsafe_allow_html=True,
    )
    st.stop()


# ---------------------------------------------------------------------------
# Main Chat Window (ChatGPT Clean Design)
# ---------------------------------------------------------------------------

# Active Document Header Banner
if st.session_state.active_docs:
    active_name = st.session_state.active_docs[0]
    st.markdown(
        f"<div style='display: flex; align-items: center; justify-content: space-between; "
        f"padding: 0.4rem 0.8rem; background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.08); "
        f"border-radius: 8px; margin-bottom: 1.25rem; font-size: 0.82rem; color: #9ca3af;'>"
        f"<span>📄 <strong>{active_name}</strong> &nbsp;•&nbsp; {len(st.session_state.chunks)} passages</span>"
        f"<span style='color: #60a5fa;'>● Ready</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

# Clean Welcome Empty State
if not st.session_state.messages and not st.session_state.get("is_generating"):
    st.markdown(
        """
        <div style='text-align: center; margin-top: 2rem; margin-bottom: 2rem;'>
            <h1 style='font-size: 2rem; font-weight: 600; margin-bottom: 0.5rem;'>What can I help you research?</h1>
            <p style='color: #9ca3af; font-size: 0.92rem;'>Ask questions grounded strictly in your papers with verified page citations.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not st.session_state.chunks:
        col_c1, col_c2, col_c3 = st.columns([1, 2, 1])
        with col_c2:
            st.markdown(
                """
                <div style='background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.08); border-radius: 12px; padding: 1.5rem; text-align: center;'>
                    <h4 style='margin-top: 0; margin-bottom: 0.5rem;'>Choose a document to begin</h4>
                    <p style='color: #888; font-size: 0.85rem; margin-bottom: 1.25rem;'>Load our sample research paper or upload your own PDF.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            col_b1, col_b2 = st.columns(2)
            with col_b1:
                if st.button("📄 Load sample paper", type="primary", use_container_width=True, key="empty_sample_btn"):
                    if load_sample_document(api_key):
                        st.rerun()
            with col_b2:
                main_file = st.file_uploader("Upload PDF", type=["pdf"], key="empty_main_upload", label_visibility="collapsed")
                if main_file:
                    if st.button("Index PDF", type="secondary", use_container_width=True):
                        if index_documents([main_file], api_key):
                            st.rerun()
    else:
        # Suggested prompt cards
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
            with st.expander(f"Sources ({len(msg['sources'])})"):
                for text, meta, rrf_score, cos_score in msg["sources"]:
                    badge = " [Table]" if meta.get("chunk_type") == "table" else ""
                    st.markdown(f"**{meta['doc']}** (Page {meta['page']}){badge}")
                    st.caption(text[:300] + ("..." if len(text) > 300 else ""))
                    st.divider()


# ---------------------------------------------------------------------------
# Input Handling & Immediate Lockout while Generating
# ---------------------------------------------------------------------------
is_busy = st.session_state.get("is_generating", False)

# Check if pending prompt was clicked from suggestions
submitted_text = None
if st.session_state.get("pending_prompt") and not is_busy:
    submitted_text = st.session_state.pending_prompt
    st.session_state.pending_prompt = None

# Chat input widget: DISABLED immediately whenever is_busy is True
typed_input = st.chat_input(
    "Assistant is responding..." if is_busy else "Ask a question about your documents...",
    disabled=is_busy,
)

if typed_input:
    # If somehow input arrived while busy, block it completely
    if is_busy:
        st.stop()
    submitted_text = typed_input

# Transition to generating state: record message, lock input, and rerun
if submitted_text and not is_busy:
    st.session_state.messages.append({"role": "user", "content": submitted_text})
    st.session_state.current_prompt = submitted_text
    st.session_state.is_generating = True
    st.rerun()


# ---------------------------------------------------------------------------
# Assistant Generation Execution (Runs only when is_generating is True)
# ---------------------------------------------------------------------------
if st.session_state.get("is_generating") and st.session_state.get("current_prompt"):
    prompt_to_answer = st.session_state.current_prompt

    with st.chat_message("assistant"):
        t0 = time.time()
        sources = []
        retrieved_triples = []
        retrieval_mode = "Direct Response"

        # Hybrid Retrieval
        if st.session_state.chunks:
            with st.spinner("Searching documents..."):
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

        # Post-generation citation check
        final_answer = raw_answer
        if retrieved_triples and not raw_answer.startswith(IDONTKNOW):
            verified_answer, is_grounded, cit_stats = verify_and_filter_citations(
                raw_answer, retrieved_triples, st.session_state.active_docs
            )
            final_answer = verified_answer

        is_valid_answer = not final_answer.startswith(IDONTKNOW)
        if sources and is_valid_answer:
            with st.expander(f"Sources ({len(sources)})"):
                for text, meta, rrf_score, cos_score in sources:
                    badge = " [Table]" if meta.get("chunk_type") == "table" else ""
                    st.markdown(f"**{meta['doc']}** (Page {meta['page']}){badge}")
                    st.caption(text[:300] + ("..." if len(text) > 300 else ""))
                    st.divider()

        # Save assistant message
        st.session_state.messages.append({
            "role": "assistant",
            "content": final_answer,
            "sources": sources if is_valid_answer else [],
            "retrieval_mode": retrieval_mode,
        })

    # Clear current prompt and unlock input
    st.session_state.current_prompt = None
    st.session_state.is_generating = False
    st.rerun()


# Clean auto-scroll & strip Streamlit Cloud branding badges safely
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
