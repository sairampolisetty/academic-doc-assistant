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

# Ensure rag_engine is reloaded fresh on any changes
import rag_engine
importlib.reload(rag_engine)

from rag_engine import (
    IDONTKNOW,
    SIMILARITY_CUTOFF,
    build_bm25_index,
    chunk_academic_pages,
    embed_single_query,
    embed_texts_batched,
    evaluate_rag_triad,
    extract_document_content,
    extract_text_from_pdf,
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
        "is_generating": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_state()

# ---------------------------------------------------------------------------
# Page Configuration & Clean Dark/Light Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Academic Assistant",
    layout="centered",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 5rem;
        max-width: 48rem;
    }
    h1 {
        font-size: 1.6rem;
        font-weight: 600;
        letter-spacing: -0.02em;
        margin-bottom: 0.25rem;
    }
    .text-muted {
        color: #888888;
        font-size: 0.9rem;
        margin-bottom: 1.25rem;
    }
    .stButton button {
        border-radius: 6px;
    }
    #chat-bottom-anchor {
        height: 1px;
        width: 100%;
        visibility: hidden;
    }

    /* 1. Hide Main Menu (three dots) */
    #MainMenu {
        visibility: hidden !important;
        display: none !important;
    }

    /* 2. Top Header & Mobile Sidebar Toggle */
    header[data-testid="stHeader"] {
        background: transparent !important;
        display: block !important;
        visibility: visible !important;
        z-index: 1000 !important;
    }
    header [data-testid="stToolbar"],
    header [data-testid="stHeaderActionElements"],
    header a,
    .stDeployButton,
    .stAppDeployButton,
    header a[href*="github.com"],
    [data-testid="stDecoration"] {
        visibility: hidden !important;
        display: none !important;
        width: 0 !important;
        height: 0 !important;
        overflow: hidden !important;
        pointer-events: none !important;
    }
    [data-testid="collapsedControl"] {
        visibility: visible !important;
        display: flex !important;
        opacity: 1 !important;
        z-index: 999999 !important;
        position: fixed !important;
        top: 0.5rem !important;
        left: 0.5rem !important;
        background: #1e293b !important;
        border: 1px solid #3b82f6 !important;
        color: #ffffff !important;
        border-radius: 8px !important;
        padding: 6px 10px !important;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.4) !important;
    }
    [data-testid="collapsedControl"] svg {
        fill: #ffffff !important;
        stroke: #ffffff !important;
    }

    /* 3. Hide Footer ("Made with Streamlit") */
    footer, [data-testid="stFooter"] {
        visibility: hidden !important;
        display: none !important;
        height: 0 !important;
    }

    /* 4. Hide Streamlit Cloud viewer toolbar & badges (avatar, red crown button, manage app) */
    .viewerBadge_container__1QSob,
    .styles_viewerBadge__1yB5_,
    .viewerBadge_link__1S137,
    .viewerBadge_text__1JaDK,
    [class*="viewerBadge"],
    [class*="manageApp"],
    [data-testid="manage-app-button"],
    #manage-app-button,
    div[class*="ProfileButton"],
    div[class*="floatingButton"],
    div[class*="ViewerBadge"],
    div[class*="HostBadge"],
    div[class*="ConnectionStatus"],
    [data-testid="stStatusWidget"] {
        visibility: hidden !important;
        display: none !important;
        opacity: 0 !important;
        pointer-events: none !important;
        height: 0 !important;
        width: 0 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

api_key = get_api_key()


# ---------------------------------------------------------------------------
# Ingestion Helper
# ---------------------------------------------------------------------------
def index_documents(files, key: str):
    all_chunks = []
    all_metas = []
    doc_names = []

    with st.spinner("Processing documents..."):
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
# Sidebar (ChatGPT-style navigation & documents)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.subheader("Academic Assistant")
    st.caption("Document-grounded research tool")

    if st.button("New Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_prompt = None
        st.rerun()

    st.divider()

    st.markdown("**Documents**")
    uploaded = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    col1, col2 = st.columns([1, 1])
    with col1:
        process_btn = st.button(
            "Process",
            type="primary",
            use_container_width=True,
            disabled=not uploaded,
        )
    with col2:
        load_sample = st.button("Load sample", use_container_width=True)

    # Active documents status
    if st.session_state.active_docs:
        st.caption(
            f"Active: {len(st.session_state.active_docs)} file(s), "
            f"{len(st.session_state.chunks)} passages indexed."
        )
        for d in st.session_state.active_docs:
            st.text(f"• {d}")

    # Settings
    top_k: int = 4
    dense_ratio: float = 0.6
    use_reranker: bool = True
    with st.expander("Settings"):
        top_k = st.slider("Passages retrieved", 2, 8, 4)
        dense_ratio = st.slider("Dense / Sparse balance", 0.0, 1.0, 0.6, 0.1)
        use_reranker = st.toggle(
            "Use reranker",
            value=True,
            help="Apply Cross-Encoder reranking to hybrid retrieval candidates",
        )

    # Knowledge Base (.npz) Export / Import
    with st.expander("Knowledge Base (.npz)"):
        st.caption("Save or restore precomputed embeddings with zero API cost.")
        if st.session_state.chunks and st.session_state.embeddings is not None:
            import io
            npz_buf = io.BytesIO()
            np.savez_compressed(
                npz_buf,
                chunks=np.array(st.session_state.chunks, dtype=object),
                docs=np.array([m["doc"] for m in st.session_state.metas]),
                pages=np.array([m["page"] for m in st.session_state.metas]),
                chunk_ids=np.array([m["chunk_id"] for m in st.session_state.metas]),
                chunk_types=np.array([m.get("chunk_type", "text") for m in st.session_state.metas]),
                vectors=st.session_state.embeddings,
            )
            st.download_button(
                "Export Knowledge Base (.npz)",
                data=npz_buf.getvalue(),
                file_name="academic_knowledge_base.npz",
                mime="application/octet-stream",
                use_container_width=True,
            )

        uploaded_kb = st.file_uploader(
            "Import .npz Knowledge Base",
            type=["npz"],
            key="kb_npz_uploader",
        )
        if uploaded_kb is not None:
            try:
                data = np.load(uploaded_kb, allow_pickle=True)
                loaded_chunks = [str(c) for c in data["chunks"]]
                docs = [str(d) for d in data["docs"]]
                pages = [int(p) for p in data["pages"]]
                chunk_ids = [str(cid) for cid in data["chunk_ids"]]
                chunk_types = (
                    [str(ct) for ct in data["chunk_types"]]
                    if "chunk_types" in data
                    else ["text"] * len(loaded_chunks)
                )

                loaded_metas = []
                for idx in range(len(loaded_chunks)):
                    loaded_metas.append({
                        "doc": docs[idx],
                        "page": pages[idx],
                        "chunk_id": chunk_ids[idx],
                        "chunk_type": chunk_types[idx],
                        "char_count": len(loaded_chunks[idx]),
                    })

                st.session_state.chunks = loaded_chunks
                st.session_state.metas = loaded_metas
                st.session_state.embeddings = data["vectors"]
                st.session_state.bm25_index = build_bm25_index(loaded_chunks)
                st.session_state.active_docs = list(dict.fromkeys(docs))
                st.session_state.messages = []
                st.success(f"Imported {len(loaded_chunks)} passages across {len(st.session_state.active_docs)} document(s)!")
                st.rerun()
            except Exception as e:
                st.error(f"Failed to load .npz file: {e}")

    # Viva Benchmark Tool
    with st.expander("Benchmark Evaluation"):
        st.caption("Quantitative RAG Triad audit (Faithfulness & Relevance)")
        bench_query = st.text_input(
            "Audit query",
            value="What is the mathematical formulation of attention?",
        )
        if st.button("Run Audit", use_container_width=True):
            if not api_key:
                st.error("API key missing in .env.")
            elif not st.session_state.chunks:
                st.error("Upload a document first.")
            else:
                with st.spinner("Auditing..."):
                    q_vec = embed_single_query(bench_query, api_key)
                    hits = hybrid_search(
                        bench_query,
                        q_vec,
                        st.session_state.embeddings,
                        st.session_state.chunks,
                        st.session_state.bm25_index,
                        k=top_k * 2 if use_reranker else top_k,
                    )
                    if use_reranker and hits:
                        hits, _ = rerank_candidates(
                            bench_query, hits, st.session_state.chunks, top_k=top_k, use_reranker=True
                        )
                    top_cos = hits[0][2] if hits else 0.0
                    if not hits or top_cos < SIMILARITY_CUTOFF:
                        ans = IDONTKNOW
                        ctx_list = []
                    else:
                        retrieved = [
                            (st.session_state.chunks[i], st.session_state.metas[i], c)
                            for i, _, c, _ in hits
                        ]
                        ans = generate_grounded_answer(bench_query, retrieved, api_key)
                        ctx_list = [st.session_state.chunks[i] for i, _, _, _ in hits]
                    metrics = evaluate_rag_triad(bench_query, ans, ctx_list, api_key)
                    st.write(f"**Faithfulness:** {metrics.get('faithfulness', 0)}%")
                    st.write(f"**Context Relevance:** {metrics.get('context_relevance', 0)}%")
                    st.write(f"**Answer Relevance:** {metrics.get('answer_relevance', 0)}%")
                    st.write(f"**Verdict:** {metrics.get('verdict', 'N/A')}")

# Handle file uploads
if process_btn and uploaded:
    if not api_key:
        st.error("API key is not configured. Set GEMINI_API_KEY in .env.")
    else:
        if index_documents(uploaded, api_key):
            st.success("Indexed successfully.")
            st.rerun()

# Handle sample document loading
if load_sample:
    if not api_key:
        st.error("API key is not configured. Set GEMINI_API_KEY in .env.")
    else:
        if load_sample_document(api_key):
            st.success("Sample paper loaded.")
            st.rerun()
        else:
            st.error("Sample document not found in sample_docs/.")


# ---------------------------------------------------------------------------
# Main Chat Interface (Clean ChatGPT Style)
# ---------------------------------------------------------------------------
if not api_key:
    st.markdown("<h1>Academic Assistant</h1>", unsafe_allow_html=True)
    st.markdown(
        "<p class='text-muted'>To enable document analysis and question answering, "
        "connect your free Gemini API key once below. It will be saved locally to your <code>.env</code> file.</p>",
        unsafe_allow_html=True,
    )
    with st.form("api_key_form"):
        key_input = st.text_input("Gemini API Key", type="password", placeholder="Paste your API key here (AIzaSy...)")
        submitted = st.form_submit_button("Save and Start", type="primary")
        if submitted and key_input.strip():
            save_api_key_to_env(key_input)
            st.rerun()

    st.markdown(
        "<span style='font-size: 0.85rem; color: #888;'>"
        "Need a key? Get one 100% free at <a href='https://aistudio.google.com' target='_blank'>aistudio.google.com</a> (takes 1 minute, no credit card required)."
        "</span>",
        unsafe_allow_html=True,
    )
    st.stop()

# Header with Clear Chat option
col_h1, col_h2 = st.columns([4, 1])
with col_h1:
    st.markdown("<h1>Academic Assistant</h1>", unsafe_allow_html=True)
with col_h2:
    if st.session_state.messages:
        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.pending_prompt = None
            st.rerun()

# Active document banner on the main screen
if st.session_state.chunks:
    doc_summary = ", ".join(st.session_state.active_docs)
    col_doc_info, col_doc_switch = st.columns([3, 1])
    with col_doc_info:
        st.markdown(
            f"<div style='background: rgba(255, 255, 255, 0.04); border: 1px solid rgba(255, 255, 255, 0.1); "
            f"border-radius: 6px; padding: 0.45rem 0.75rem; font-size: 0.82rem; color: #bbb;'>"
            f"Active: <strong>{doc_summary}</strong> ({len(st.session_state.chunks)} passages)"
            f"</div>",
            unsafe_allow_html=True,
        )
    with col_doc_switch:
        with st.popover("Switch PDF"):
            more_files = st.file_uploader(
                "Upload new PDF",
                type=["pdf"],
                accept_multiple_files=True,
                key="main_switch_pdf_uploader",
            )
            if st.button("Process & Replace", key="main_switch_process", disabled=not more_files, use_container_width=True):
                if index_documents(more_files, api_key):
                    st.success("New document loaded.")
                    st.rerun()

# Empty State: Clean welcome screen
if not st.session_state.messages:
    st.markdown(
        "<p class='text-muted'>Ask questions grounded in your research papers, lecture notes, or textbooks.</p>",
        unsafe_allow_html=True,
    )

    if not st.session_state.chunks:
        st.markdown(
            """
            <div style="background: rgba(255, 255, 255, 0.03); border: 1px solid rgba(255, 255, 255, 0.1); border-radius: 10px; padding: 1.25rem; margin-bottom: 1.25rem;">
                <h4 style="margin-top:0; margin-bottom: 0.35rem; font-size: 1.1rem; color: #f3f4f6;">Start by Loading a Document</h4>
                <p style="color: #9ca3af; font-size: 0.88rem; margin-bottom: 1rem;">
                    Load the built-in research paper instantly, or upload any PDF directly below.
                </p>
                <div style="font-size: 0.82rem; color: #60a5fa; margin-bottom: 1rem; display: flex; align-items: center; gap: 6px;">
                    <span>📱 <strong>Mobile tip:</strong> Tap the <strong>&gt;&gt;</strong> button at the top-left to open settings anytime.</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_m1, col_m2 = st.columns([1, 1])
        with col_m1:
            if st.button("📄 Load sample paper", type="primary", use_container_width=True, key="main_load_sample_btn"):
                if load_sample_document(api_key):
                    st.rerun()
                else:
                    st.error("Sample document not found in sample_docs/.")
        with col_m2:
            st.caption("Auto-indexes the landmark *Attention is All You Need* paper (including formulas and Table 1 benchmark).")

        st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)
        st.markdown("**Or upload your own PDF:**")
        main_uploaded_files = st.file_uploader(
            "Choose PDF file(s)",
            type=["pdf"],
            accept_multiple_files=True,
            key="main_welcome_pdf_uploader",
            label_visibility="collapsed",
        )
        if main_uploaded_files:
            if st.button("🚀 Process and Start Chatting", type="primary", use_container_width=True, key="main_welcome_process_btn"):
                if index_documents(main_uploaded_files, api_key):
                    st.success("Document indexed successfully.")
                    st.rerun()
    else:
        st.markdown("**Suggested prompts:**")
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("What is the mathematical formulation of attention?", use_container_width=True):
                st.session_state.pending_prompt = "What is the mathematical formulation of attention?"
                st.rerun()
            if st.button("What datasets and benchmark results were reported?", use_container_width=True):
                st.session_state.pending_prompt = "What datasets and benchmark results were reported?"
                st.rerun()
        with col_b:
            if st.button("What are the main limitations discussed?", use_container_width=True):
                st.session_state.pending_prompt = "What are the main limitations discussed?"
                st.rerun()
            if st.button("Who won the 1994 FIFA World Cup? (Honesty test)", use_container_width=True):
                st.session_state.pending_prompt = "Who won the 1994 FIFA World Cup?"
                st.rerun()

# Display Conversation History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("retrieval_mode") and msg["role"] == "assistant":
            st.caption(f"Mode: {msg['retrieval_mode']}")
        if msg.get("sources"):
            with st.expander(f"Sources ({len(msg['sources'])})"):
                for text, meta, rrf_score, cos_score in msg["sources"]:
                    type_badge = " [Table]" if meta.get("chunk_type") == "table" else ""
                    st.markdown(
                        f"**{meta['doc']}** (Page {meta['page']}){type_badge} — *Relevance: {cos_score:.2f}*"
                    )
                    st.caption(text[:400] + ("..." if len(text) > 400 else ""))
                    st.divider()

# Input Bar: Captures input from either clicked suggestion button or chat input
is_busy = st.session_state.get("is_generating", False)
user_input = None
if st.session_state.get("pending_prompt") and not is_busy:
    user_input = st.session_state.pending_prompt
    st.session_state.pending_prompt = None
elif typed_query := st.chat_input(
    "Assistant is responding..." if is_busy else "Ask a question about your documents...",
    disabled=is_busy,
):
    user_input = typed_query

if user_input and not is_busy:
    st.session_state.is_generating = True

    # Display user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Assistant response
    with st.chat_message("assistant"):
        t0 = time.time()
        sources = []
        retrieved_triples = []
        retrieval_mode = "Direct Response"

        # Run retrieval if documents are loaded
        if st.session_state.chunks:
            with st.spinner("Searching documents..."):
                # Fast embedding of the query
                q_vec = embed_single_query(user_input, api_key)

                # Candidate retrieval pool
                candidate_k = top_k * 2 if use_reranker else top_k
                hits = hybrid_search(
                    query=user_input,
                    query_vec=q_vec,
                    matrix=st.session_state.embeddings,
                    chunks=st.session_state.chunks,
                    bm25_index=st.session_state.bm25_index,
                    k=candidate_k,
                    dense_weight=dense_ratio,
                    sparse_weight=round(1.0 - dense_ratio, 2),
                )

                if hits:
                    hits, retrieval_mode = rerank_candidates(
                        query=user_input,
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

        # Unified ChatGPT-style streaming for ALL questions
        try:
            stream = generate_grounded_answer_stream(
                query=user_input,
                retrieved_chunks=retrieved_triples,
                api_key=api_key,
                chat_history=st.session_state.messages,
                active_docs=st.session_state.active_docs,
            )
            answer = st.write_stream(stream)
        except Exception:
            answer = generate_grounded_answer(
                query=user_input,
                retrieved_chunks=retrieved_triples,
                api_key=api_key,
                chat_history=st.session_state.messages,
                active_docs=st.session_state.active_docs,
            )
            st.markdown(answer)

        elapsed = time.time() - t0

        if not answer or not isinstance(answer, str):
            answer = IDONTKNOW

        # Post-generation claim-level citation check
        if retrieved_triples and not answer.startswith(IDONTKNOW):
            verified_answer, is_grounded, cit_stats = verify_and_filter_citations(
                answer, retrieved_triples, st.session_state.active_docs
            )
            if verified_answer != answer:
                answer = verified_answer

        is_valid_answer = not answer.startswith(IDONTKNOW)
        if sources and is_valid_answer:
            with st.expander(f"Sources ({len(sources)})"):
                for text, meta, rrf_score, cos_score in sources:
                    type_badge = " [Table]" if meta.get("chunk_type") == "table" else ""
                    st.markdown(
                        f"**{meta['doc']}** (Page {meta['page']}){type_badge} — *Relevance: {cos_score:.2f}*"
                    )
                    st.caption(text[:400] + ("..." if len(text) > 400 else ""))
                    st.divider()

        st.caption(f"Answered in {elapsed:.1f}s | Retrieval: {retrieval_mode}")

        # Save assistant message to session history
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": sources if is_valid_answer else [],
            "retrieval_mode": retrieval_mode,
        })

    st.session_state.is_generating = False
    st.rerun()

# Auto-scroll directly inside the page and strip Streamlit Cloud branding badges
st.html(
    """
    <div id="chat-bottom-anchor"></div>
    <script>
    (function() {
        function scrollDown() {
            var el = document.getElementById('chat-bottom-anchor');
            if (el) {
                el.scrollIntoView({ behavior: 'smooth', block: 'end' });
                return;
            }
            var container = document.querySelector('[data-testid="stAppViewContainer"]') ||
                            document.querySelector('[data-testid="stMain"]') ||
                            document.querySelector('section.main') ||
                            document.documentElement;
            if (container) {
                container.scrollTo({ top: container.scrollHeight, behavior: 'smooth' });
            }
        }
        scrollDown();
        setTimeout(scrollDown, 50);
        setTimeout(scrollDown, 150);
        setTimeout(scrollDown, 300);
        setTimeout(scrollDown, 600);

        function removeCloudBadges() {
            var selectors = [
                '#MainMenu',
                'footer',
                '[data-testid="stFooter"]',
                '[data-testid="stDecoration"]',
                '[data-testid="stToolbar"]',
                '[data-testid="stHeaderActionElements"]',
                '.stDeployButton',
                'header a',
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
                            el.style.setProperty('opacity', '0', 'important');
                            el.style.setProperty('pointer-events', 'none', 'important');
                        });
                    } catch(e) {}
                });
            });
        }
        removeCloudBadges();
        setInterval(removeCloudBadges, 800);
    })();
    </script>
    """
)
