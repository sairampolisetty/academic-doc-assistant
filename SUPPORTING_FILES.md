# Supporting Software and Files

## 1. Required Software

| Software | Purpose | Notes |
| --- | --- | --- |
| **Python 3.10+** (verified on **Python 3.13**) | Core runtime for Streamlit UI, RAG pipeline, evaluation, and tests | `PYTHONUTF8=1` and `PYTHONIOENCODING=utf-8` recommended on Windows |
| **pip** | Python package installer | Used with `requirements.txt` |
| **Git** | Version control and repository management | Optional for running locally |
| **Google Gemini API Key** | Dense embeddings (`gemini-embedding-001`) and grounded answer generation / semantic claim verification | Obtainable from Google AI Studio (`https://aistudio.google.com`) |
| **Modern Web Browser** | Accessing the Streamlit web UI | Runs locally on `http://localhost:8501` |

---

## 2. Required Python Libraries (`requirements.txt`)

| Library | Version Constraint | Role in Project |
| --- | --- | --- |
| `streamlit` | `>=1.35.0` | Interactive web UI, chat interface, sidebar, and page evidence viewer |
| `google-genai` | `>=1.0.0` | Official Gemini SDK for embeddings, generation, and semantic verification |
| `pypdf` | `>=4.2.0` | Page-by-page PDF text extraction |
| `pdfplumber` | `>=0.11.0` | Structured table extraction from academic PDFs |
| `fonttools` | `>=4.50.0` | Font parsing support used by `pdfplumber` / PDF processing |
| `numpy` | `>=1.24.0` | Vector operations and cosine similarity retrieval |
| `python-dotenv` | `>=1.0.0` | Loading `GEMINI_API_KEY` from `.env` |
| `rank-bm25` | `>=0.2.2` | Sparse BM25 lexical retrieval for Hybrid RAG (combined with dense search via RRF) |
| `sentence-transformers` | `>=2.2.0` | Cross-Encoder reranking (`ms-marco-MiniLM-L-6-v2`) with lightweight fallback if unavailable |
| `pymupdf` | `>=1.24.0` | Rendering PDF pages to images and highlighting matched evidence rectangles |

Install all dependencies with:

```bash
pip install -r requirements.txt
```

---

## 3. Configuration & Supporting Files

| File / Directory | Purpose |
| --- | --- |
| [requirements.txt](requirements.txt) | Lists all required Python dependencies |
| [.env.example](.env.example) | Template environment file showing `GEMINI_API_KEY=your_key_here` |
| `.env` | Local environment file (not committed to Git) storing your actual `GEMINI_API_KEY` |
| [.streamlit/config.toml](.streamlit/config.toml) | Streamlit server (`port = 8501`, `headless = true`), telemetry (`gatherUsageStats = false`), and dark theme settings |
| [app.py](app.py) | Main Streamlit application (chat UI, sidebar document manager, Claim Evidence panel, Page Evidence Highlighter, Citation Audit JSON export) |
| [rag_engine.py](rag_engine.py) | Core Hybrid RAG engine (PDF/table extraction, chunking, embeddings, BM25 + RRF, reranking, grounded generation, semantic claim verification, page highlighting) |
| [start.py](start.py) | Launcher script that sets UTF-8 encoding on Windows, bypasses Streamlit onboarding prompt, and starts `app.py` |
| [run.ps1](run.ps1) / [run.bat](run.bat) | Windows PowerShell and Batch convenience scripts to run `start.py` |
| [ingest.py](ingest.py) | Standalone ingestion utility script |
| [evaluate.py](evaluate.py) | Evaluation harness for retrieval, citation verification, and abstention benchmarks |
| `evaluation/` | Gold verifier evaluation dataset, scripts documentation (`evaluation/README.md`), and evaluation report (`evaluation/report.md`) |
| `sample_docs/` | Built-in sample academic paper (`attention_mechanism_study.pdf`) for one-click testing |
| `tests/test_rag.py` | Unit tests covering chunking, retrieval, citation verification, page highlighting, and audit export |

---

## 4. Instructions to Run the Project

### Step 1: Clone the Repository & Install Dependencies

```bash
git clone https://github.com/sairampolisetty/academic-doc-assistant.git
cd academic-doc-assistant
pip install -r requirements.txt
```

### Step 2: Configure Environment Variables

Copy `.env.example` to `.env` and add your Gemini API key:

```bash
# Windows PowerShell
Copy-Item .env.example .env
```

Edit `.env`:

```env
GEMINI_API_KEY=your_actual_gemini_api_key
```

### Step 3: Run the Application

**Option A — Using Streamlit directly:**

```bash
streamlit run app.py
```

**Option B — Using the Windows launcher (`start.py` / `run.ps1` / `run.bat`):**

```bash
python start.py
```

Or on Windows PowerShell:

```powershell
.\run.ps1
```

Then open **`http://localhost:8501`** in your browser.

### Step 4: Run Tests & Evaluation (Optional)

Run the unit test suite:

```bash
python -m unittest tests/test_rag.py
```

Run the evaluation benchmark:

```bash
python evaluate.py
```
