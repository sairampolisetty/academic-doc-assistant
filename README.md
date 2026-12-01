# 🎓 Academic Document Assistant (Hybrid RAG)

> **Auditability-first Hybrid RAG for academic documents.** The proposed system outperforms the base paper in citation auditability and evidence grounding for student academic use. Built for research papers, lecture notes, and textbooks with **Hybrid Search (Dense + BM25)**, **Semantic Claim-Level Citation Verification**, **Visual Page Evidence Highlighting**, **Citation Audit JSON Export**, and **Abstention Control**.

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-red.svg)](https://streamlit.io/)
[![Gemini API](https://img.shields.io/badge/AI-Google%20Gemini%20(Free%20Tier)-green.svg)](https://aistudio.google.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Zero Subscription](https://img.shields.io/badge/Cost-%240.00%20(100%25%20Free)-success.svg)](#)

---

## 🌟 Why This Stands Out (Beyond Ordinary College RAG Bots)

Most student RAG projects use naive character splitting and basic single-prompt retrieval. This project implements state-of-the-art information retrieval techniques with zero paid subscriptions:

1. **Hybrid Retrieval (Dense + Sparse with RRF):**
   * Combines **Dense Semantic Embeddings** (`gemini-embedding-001`) with **Sparse Keyword Matching** (`BM25 Okapi`).
   * Fuses candidate rankings using **Reciprocal Rank Fusion (RRF)**:
     $$\text{RRF}(d) = \frac{0.6}{60 + \text{rank}_{\text{dense}}(d)} + \frac{0.4}{60 + \text{rank}_{\text{sparse}}(d)}$$
   * Accurately catches both abstract concepts and exact technical tokens, formulas, and acronyms.

2. **Optional Cross-Encoder Reranking:**
   * Re-evaluates top RRF candidates with `cross-encoder/ms-marco-MiniLM-L6-v2` (when `sentence-transformers` is installed) or `Lightweight Reranker Fallback`.
   * On our small 5-paper corpus, reranking improves claim support and faithfulness, while Hybrid RRF alone achieves better retrieval ranking (MRR / Precision@1).
   * Toggleable in real time via the UI settings sidebar.

3. **PDF Table Extraction to Searchable Markdown:**
   * Extracts vector tables page-by-page using `pdfplumber`.
   * Converts structured data into clean GitHub-Flavored Markdown (`chunk_type="table"`).
   * Makes tabular numerical benchmarks, BLEU scores, and speedups directly searchable alongside text.

4. **Semantic Claim-Level Citation Verification & Evidence Display:**
   * The verifier uses Gemini as an LLM-as-judge semantic checker plus deterministic numeric/entity safety checks. It improves auditability but is not a replacement for human review.
   * Streamed answers are buffered and verified *before* display so unverified raw text is never shown to the user.
   * Each claim is classified as `SUPPORTED`, `PARTIALLY_SUPPORTED` (rewritten and re-verified semantically before keeping), `CONTRADICTED`, or `UNSUPPORTED`, with `lexical_fallback` labeled honestly when semantic verification is unavailable.
   * Extracted verbatim evidence sentences or Markdown table rows are displayed in a collapsible **Claim Evidence** panel in the UI, with a **"View page evidence"** toggle (powered by `PyMuPDF`) that renders the exact PDF page and highlights the supporting text or table row, plus a **JSON Citation Audit Export** for the latest answer.
   * The system provides visual page-level evidence grounding for every verified claim.
   * If no supported claims remain, the system abstains with:
     > *"I don't know — that information is not in the uploaded documents."*

5. **Built-in Reproducible Benchmark Suite (`evaluate.py`):**
   * Automatically benchmarks 4 modes: **Dense Only**, **BM25 Only**, **Hybrid RRF**, and **Hybrid RRF + Reranker**.
   * Measures **Recall@5**, **MRR**, **Precision@1**, **Citation Format Compliance**, **Cited Page Validity**, **Claim Support Accuracy**, **Contradiction Rate**, **Unsupported Claim Rate**, **Faithfulness** *(lexical claim support, not RAGAS)*, **Answer Relevance**, and **Abstention Accuracy** across 56 queries (including adversarial, numeric trap, and table trap questions).

6. **Academic Utility Suite:**
   * **LaTeX Math Rendering:** Displays formulas cleanly ($E = mc^2$ and block equations).
   * **Executive Research Briefs:** 1-click synthesis of Problem, Methodology, Results, and Limitations.
   * **BibTeX Exporter:** Instant `@article` reference formatting.
   * **Persistent Knowledge Base:** Export and import pre-computed embeddings as `.npz` files with zero API costs on reload.

---

## ⚖️ Comparison: Base Paper vs. This Project

This project is an **auditability-first Hybrid RAG for academic documents**. **The proposed system outperforms the base paper in citation auditability and evidence grounding for student academic use**, while the base paper (*"Multimodal Hybrid Retrieval-Augmented Generation for Scientific Document Understanding using Open-Source SLMs"*) remains stronger in **multimodal figure understanding, local SLM privacy, and benchmark scale**:

| Dimension | Base Research Paper | Academic Document Assistant (This Project) | Stronger Here |
| :--- | :--- | :--- | :---: |
| **Focus** | Local SLM inference & multimodal document understanding | Auditability-first Hybrid RAG with claim verification & visual grounding | **This Project (Auditability)** |
| **Retrieval** | Hybrid retrieval + local Cross-Encoder | Gemini Dense + BM25 Okapi + RRF + optional Cross-Encoder / fallback | Comparable |
| **Citation Level** | Document / passage level | Strict claim-level `[Document: filename, Page: N]` per sentence | **This Project** |
| **Claim Verification** | None (unverified generation) | Gemini LLM-as-judge semantic checker + deterministic numeric/entity safety + `lexical_fallback` | **This Project** |
| **Evidence Grounding** | Retrieved text passages | Extracted verbatim sentence/table-row evidence + PyMuPDF visual page highlight | **This Project** |
| **Abstention Control** | Prompt / parameter driven | Dual-layer: `SIMILARITY_CUTOFF = 0.38` + post-verification abstention | **This Project** |
| **Audit Export** | None | Downloadable JSON audit report (`kept`/`removed` claims, labels, evidence) | **This Project** |
| **Deployment Cost** | Local GPU workstation (RTX 4060 Ti 8 GB VRAM) | **$0.00** (Free Gemini API tier + Streamlit Community Cloud, 1 GB RAM) | **This Project** |
| **Multimodal Figure Understanding** | `Qwen2-VL-2B` (~1.39 GB VRAM) for charts/figures | Text + `pdfplumber` tables + figure caption tags *(no raw diagram CV)* | **Base Paper** |
| **Local Privacy** | 100% offline local SLM weights | Relies on Google Gemini cloud API | **Base Paper** |
| **Benchmark Scale** | Large multi-benchmark VLM/SLM evaluation | 56-query multi-PDF RAG suite + 52-claim evidence-checked gold verifier set | **Base Paper** |

### 🔍 Honest Limitations
* **Human Review Still Required:** The verifier uses Gemini as an LLM-as-judge semantic checker plus deterministic numeric/entity safety checks. It improves auditability but is not a replacement for human review.
* **No Raw Diagram Computer Vision:** While tables are extracted into structured Markdown text, figure captions are tagged (`chunk_type="figure_caption"`), and **visual page-level evidence grounding** highlights matched text on rendered PDF pages, raw raster diagrams (flowcharts, architecture plots) are not visually interpreted by a vision model.
* **Extractable Text Required for Highlighting:** Page evidence highlighting depends on extractable PDF text; scanned PDFs may need OCR, which is not added in this feature.
* **API Dependency:** Relies on Google Gemini free-tier API for embeddings, generation, and semantic claim verification (falling back to `lexical_fallback` when unavailable) rather than fully offline local SLM weights.
* **Evaluation Scope:** Multi-document evaluation suite across 5 domain papers (56 questions), evaluating factual, table, conversational, citation, abstention, adversarial, numeric-trap, and table-trap tasks.

---

## 🏛️ System Architecture Flow

```
PDF Document
    │
    ├──► Layout-Aware Text Extraction (pypdf layout mode) ──► Recursive Semantic Chunking [chunk_type: text / figure_caption]
    │                                                                   │
    └──► Vector Table Extraction (pdfplumber) ──► Markdown Conversion ──► [chunk_type: table]
                                                                        │
                                                                        ▼
                                                   Gemini Embeddings + BM25 Okapi Indexing
                                                                        │
                                                                        ▼
User Query ──► Contextual Query Rewrite ──► Hybrid Retrieval (Reciprocal Rank Fusion)
                                                                        │
                                                                        ▼
                                                        Optional Cross-Encoder Reranking
                                                                        │
                                                                        ▼
                                                    Anti-Hallucination Cutoff (>= 0.38)
                                                                        │
                                                                        ├─── [< 0.38] ──► "I don't know..."
                                                                        │
                                                                        └─── [>= 0.38]
                                                                                │
                                                                                ▼
                                                                Grounded LLM Generation
                                                                                │
                                                                                ▼
                                                            Claim-Level Citation Verification
                                                            [Document: filename, Page: N]
                                                                                │
                                                                                ▼
                                                                Final Answer + Source Badges
```

---

## 📁 Repository Structure

```
academic-doc-assistant/
├── app.py                  # Streamlit Web Application (UI, Tabs, Visualizer)
├── rag_engine.py           # Core RAG Algorithms (Chunking, Hybrid Search, RRF, LLM)
├── ingest.py               # Standalone Headless CLI Ingestion Script
├── requirements.txt        # Lightweight, zero-cost dependencies
├── .env.example            # Environment template for Gemini API key
├── HOW_IT_WORKS.md         # Comprehensive viva defense & technical cheat-sheet
├── documents/              # Directory for PDFs to ingest via CLI
└── sample_docs/            # Pre-packaged sample paper for instant live testing
    └── attention_mechanism_study.pdf
```

---

## 🚀 Quickstart (Local Run in 3 Minutes)

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/your-username/academic-doc-assistant.git
cd academic-doc-assistant
pip install -r requirements.txt
```

### 2. Configure Free Gemini API Key
Get a 100% free Gemini API key from [Google AI Studio](https://aistudio.google.com) (no credit card required).

Create a `.env` file from the example:
```bash
cp .env.example .env
```
Inside `.env`:
```ini
GEMINI_API_KEY=AIzaSy...your_key_here
```

### 3. Launch the Application
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`. Click **"Load Sample Paper"** in the sidebar to try it immediately!

---

## 🌐 How to Deploy 100% Free on Streamlit Cloud

You **do not need any paid hosting, VPS, or cloud subscription**. Streamlit Community Cloud hosts this app with a free public link and automated SSL:

1. **Push your code to GitHub:**
   ```bash
   git add .
   git commit -m "feat: complete academic doc assistant with hybrid rag"
   git push origin main
   ```
   *(Ensure `.env` is ignored by `.gitignore` so your API key is never pushed!)*

2. **Sign in to Streamlit Community Cloud:**
   * Go to [share.streamlit.io](https://share.streamlit.io) and log in with your GitHub account.

3. **Deploy New App:**
   * Click **"Create app"** $\rightarrow$ **"Deploy a public app from GitHub"**.
   * Select your repository: `your-username/academic-doc-assistant`.
   * Branch: `main`.
   * Main file path: `app.py`.

4. **Set Up the Secret API Key:**
   * Under **Advanced settings** $\rightarrow$ **Secrets**, paste:
     ```toml
     GEMINI_API_KEY = "AIzaSy...your_actual_key"
     ```
   * Click **Save** and **Deploy**.

5. **Share Your App:**
   * Your app will be live at `https://<your-custom-name>.streamlit.app` in under 2 minutes. Share this link on your resume, LinkedIn, and during your project viva!

---

## 🖥️ CLI Batch Ingestion (Headless)

To pre-index a large collection of textbooks or papers without opening the browser:
```bash
# Place PDFs into documents/ folder
python ingest.py --folder documents --chunk-size 800 --out knowledge_base.npz
```
You can then upload `knowledge_base.npz` directly into the web UI using the sidebar.

---

## 🧪 Testing the Anti-Hallucination Guardrail

Professors test RAG systems by asking questions that are intentionally **not** present in the document.

1. Load `attention_mechanism_study.pdf`.
2. Ask: *"What is the capital of Australia?"* or *"Who won the 1994 FIFA World Cup?"*
3. **Observed Output:**
   > *"I don't know — that information is not in the uploaded documents."*
4. **Why it happens:** The system evaluates cosine similarity and BM25 alignment. If the top candidate score falls below `SIMILARITY_CUTOFF` (0.38), the query is blocked before reaching the generator, eliminating hallucinations.

---

## 📖 Viva Preparation

Read [HOW_IT_WORKS.md](HOW_IT_WORKS.md) for in-depth mathematical formulations of Reciprocal Rank Fusion, cosine distance vs. Euclidean metrics, the RAG Triad, and model viva answers for external examiners.

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for details.
