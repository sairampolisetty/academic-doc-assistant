# 🧪 Multi-Document Evaluation & Benchmark Suite

This directory contains the reproducible benchmark suite for **Academic Document Assistant**, designed to quantitatively measure multi-document retrieval quality, grounded generation, claim-level citation accuracy, and anti-hallucination guardrails across four distinct retrieval pipelines.

---

## 🎯 Evaluated Retrieval Modes

1. **Dense Only:**
   * Cosine similarity matching using Google's `gemini-embedding-001` (3072 / 768-dim dense vectors).
   * Strengths: Semantic abstraction, conceptual paraphrasing, high-level intent matching.
   * Weakness: Misses exact technical constants, formula hyperparameters ($\beta_1 = 0.98$), or specific table cells.

2. **BM25 Only:**
   * Sparse keyword matching using `BM25Okapi` with case-insensitive tokenization.
   * Strengths: Exact technical identifiers, formula variables, acronyms, and table cell lookups.
   * Weakness: Fails when queries use synonyms or natural language rephrasings without exact keyword overlap.

3. **Hybrid RRF (Dense + BM25):**
   * Fuses dense vector scores and sparse BM25 rankings via Reciprocal Rank Fusion:
     $$\text{RRF}(d) = \frac{0.6}{60 + \text{rank}_{\text{dense}}(d)} + \frac{0.4}{60 + \text{rank}_{\text{sparse}}(d)}$$
   * Accurately balances semantic breadth with exact keyword recall across multi-document corpora.

4. **Hybrid RRF + Reranker:**
   * Retrieves a candidate pool via Hybrid RRF, then re-scores candidates with deep token cross-interaction (`sentence-transformers` Cross-Encoder or in-memory lightweight fallback).
   * Re-evaluates ranking to elevate the most relevant table block or paragraph directly to Rank 1.
   * If `sentence-transformers` is unavailable, the pipeline honestly reports `Dense + BM25 (RRF) + Lightweight Reranker Fallback`.

---

## 📐 Evaluation Metrics

| Metric | Definition | Target |
| :--- | :--- | :---: |
| **Recall@5** | Proportion of in-document queries where the correct document and page are in the top 5 retrieved chunks. | $\ge 90\%$ |
| **MRR (Mean Reciprocal Rank)** | Reciprocal rank ($1/\text{rank}$) of the first ground-truth document and page. | $\ge 0.70$ |
| **Precision@1** | Proportion of queries where the #1 retrieved passage matches both the target document and page. | $\ge 60\%$ |
| **Citation Format Compliance** | Percentage of answers strictly conforming to `[Document: filename, Page: N]` syntax. | $100\%$ |
| **Cited Page Validity** | Proportion of cited `(document, page)` pairs that actually exist in the retrieved context pool. | $100\%$ |
| **Claim Support Accuracy** | Percentage of cited factual claims classified `SUPPORTED` (or safely reduced) by the verifier *(uses verifier labels, not independent ground truth)*. | $\ge 90\%$ |
| **Raw Contradiction Rate** | Proportion of raw generated claims flagged `CONTRADICTED` *before* filtering (numeric mismatches, table-row swaps, or polarity flips). | — |
| **Raw Unsupported Claim Rate** | Proportion of raw generated claims flagged `UNSUPPORTED` *before* filtering. | — |
| **Final Contradiction / Unsupported Rate** | Post-filter contradiction and unsupported rates measured on the verified final answer. | $0\%$ |
| **Faithfulness** | Ratio of non-trivial answer assertions supported by retrieved context. *(Note: Evaluated as lexical claim support, not RAGAS).* | $\ge 90\%$ |
| **Answer Relevance** | Keyword coverage of ground truth tokens and technical constants in the generated response. | $\ge 70\%$ |
| **Abstention Accuracy** | Correctly returning *"I don't know — that information is not in the uploaded documents."* on out-of-document and adversarial queries. | $100\%$ |
| **Average Latency** | End-to-end processing time per query in seconds. | $< 4.0\text{s}$ |

---

## 📂 Multi-Document Corpus & Dataset

The benchmark evaluates **56 questions** across a 5-paper multi-document academic corpus:

### Benchmark Corpus Papers:
1. `attention_mechanism_study.pdf` (Attention Mechanisms, Scaled Cosine, Table 1 BLEU & speedup, Figure 1 caption)
2. `resnet_vision_architecture.pdf` (Residual networks, shortcut identity mapping, Table 1 Top-1/Top-5 errors & FLOPs, Figure 1 caption)
3. `bert_pretraining_nlp.pdf` (Bidirectional Transformers, Masked LM & NSP, Table 1 GLUE scores & model sizes, Figure 1 caption)
4. `diffusion_generative_models.pdf` (DDPM, score matching, reverse U-Net denoising, Table 1 FID & Inception scores, Figure 1 caption)
5. `adam_optimizer_analysis.pdf` (Adaptive Moment Estimation, bias correction, Table 1 MNIST epochs & memory overhead, Figure 1 caption)

### Question Categories in `sample_questions.json`:
* **Factual (15 queries):** Mathematical formulations, loss objectives, architecture hyperparameters, optimizer constants.
* **Table-Based (10 queries):** Specific cell values, BLEU scores, FLOPs, FID scores, parameter counts, and memory overheads.
* **Conversational Follow-Up (10 queries):** Multi-step architectural limitations, sequential sampling latency, and degradation analyses.
* **Citation Verification (5 queries):** Precise conference and authorship citation retrieval (e.g. CVPR, NAACL, ICML, ICLR).
* **Abstention Control (10 queries):** Queries intentionally out-of-document (e.g. 1994 FIFA World Cup, capital of Australia, speed of light, Shakespeare plays, Californium atomic weight) to test the anti-hallucination cutoff (`SIMILARITY_CUTOFF = 0.38`).
* **Adversarial & Trap Queries (6 queries):** Plausible out-of-scope ML queries (`adversarial`), altered-number prompts (`numeric_trap`), and cross-row table attribution traps (`table_trap`) to stress-test semantic verification and numeric/entity safety.
* **Evidence-Checked Claim Gold Set (`claim_verification_gold.json`):** 52 standalone claim-evidence pairs (`SUPPORTED`, `PARTIALLY_SUPPORTED`, `CONTRADICTED`, `UNSUPPORTED`) prepared from extracted source PDF evidence, used to calibrate **Gemini Semantic Verification**, **Lexical Fallback**, and **Deterministic Safety Checks** separately from retrieval metrics, alongside **Verifier Accuracy**, **False-Supported Rate**, **False-Removed Rate**, **Citation Page Accuracy**, **Unsupported Removal Rate**, and **Highlight Success Rate**.

> **Limitation Note:** The verifier uses Gemini as an LLM-as-judge semantic checker plus deterministic numeric/entity safety checks. It improves auditability but is not a replacement for human review. Independent local NLI verification is documented as future work to preserve zero-cost 1 GB RAM deployment. Note also that on this small 5-paper corpus, reranking improves claim support and faithfulness, while Hybrid RRF alone achieves better retrieval ranking (MRR and Precision@1).

---

## 🚀 How to Run the Benchmark

Execute the automated benchmark across the multi-PDF corpus:

```bash
python evaluate.py \
  --dataset evaluation/sample_questions.json \
  --corpus-dir sample_docs \
  --output-csv evaluation/results.csv \
  --output-report evaluation/report.md
```

If an active Gemini API key is configured in `.env`, the benchmark runs live embedding and grounded generation with citation verification. If no API key is provided, the evaluation automatically executes in offline fallback mode without inventing results.

### Benchmark Outputs
* `evaluation/results.csv`: Complete machine-readable summary matrix and row-by-row query execution logs.
* `evaluation/report.md`: Formatted Markdown report comparing the four retrieval modes with empirical observations.
