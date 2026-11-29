# 🧪 Evaluation & Benchmark Suite

This directory contains the reproducible benchmark suite for **Academic Document Assistant**, designed to quantitatively measure retrieval quality, grounded generation, and anti-hallucination guardrails across four distinct retrieval pipelines.

---

## 🎯 Evaluated Retrieval Modes

1. **Dense Only:**
   * Cosine similarity matching using Google's `gemini-embedding-001` (768-dim vectors).
   * Strengths: Semantic abstraction, conceptual paraphrasing.
   * Weakness: Misses exact technical constants, acronyms, or specific table cells.

2. **BM25 Only:**
   * Sparse keyword matching using `BM25Okapi` with token normalization.
   * Strengths: Exact identifier, formula variable ($\beta_1$), and keyword matching.
   * Weakness: Fails when queries use synonyms or natural language rephrasings.

3. **Hybrid RRF (Dense + BM25):**
   * Fuses dense vector scores and sparse BM25 rankings via Reciprocal Rank Fusion:
     $$\text{RRF}(d) = \frac{0.6}{60 + \text{rank}_{\text{dense}}(d)} + \frac{0.4}{60 + \text{rank}_{\text{sparse}}(d)}$$
   * Balances semantic depth with exact keyword recall.

4. **Hybrid RRF + Reranker:**
   * Retrieves a candidate pool via Hybrid RRF, then re-scores candidates with Cross-Encoder token interaction.
   * Prioritizes the most relevant table block or paragraph directly to Rank 1.

---

## 📐 Evaluation Metrics

| Metric | Definition | Target |
| :--- | :--- | :---: |
| **Recall@5** | Proportion of in-document queries where the correct page is retrieved in top 5 chunks. | $\ge 90\%$ |
| **MRR (Mean Reciprocal Rank)** | Reciprocal rank ($1/\text{rank}$) of the first ground-truth passage. | $\ge 0.85$ |
| **Precision@1** | Proportion of queries where the #1 retrieved passage is on the ground-truth page. | $\ge 80\%$ |
| **Faithfulness** | Percentage of claims in generated answer grounded in retrieved context (zero hallucination). | $\ge 95\%$ |
| **Answer Relevance** | Keyword and semantic coverage of query intent against ground truth facts. | $\ge 85\%$ |
| **Citation Accuracy** | Format compliance and correctness of `[Document: ..., Page: N]` citations. | $100\%$ |
| **Abstention Accuracy** | Correctly outputting *"I don't know — that information is not in the uploaded documents."* on out-of-document queries. | $100\%$ |
| **Average Latency** | End-to-end processing time per query in seconds. | $< 3.0\text{s}$ |

---

## 📂 Dataset: `sample_questions.json`

The benchmark uses a curated 10-query academic evaluation dataset across 4 categories:

1. **Factual:** Mathematical formulations, architecture hyperparameters, optimizer constants.
2. **Table-Based:** Specific cell values, BLEU scores, speedup ratios, and per-layer complexity from extracted PDF tables.
3. **Conversational Follow-Up:** Multi-step reasoning questions on architecture limitations and cited references.
4. **Abstention (Out-of-Document):** Queries intentionally absent from the document (e.g. 1994 FIFA World Cup, capital of Australia, Schrodinger wave equation) to verify the anti-hallucination cutoff.

---

## 🚀 How to Run the Benchmark

Execute the automated benchmark script:

```bash
python evaluate.py \
  --dataset evaluation/sample_questions.json \
  --pdf sample_docs/attention_mechanism_study.pdf \
  --output-csv evaluation/results.csv \
  --output-report evaluation/report.md
```

If you do not have an active Gemini API key, the script automatically tests BM25 retrieval and offline citation & abstention logic.

### Benchmark Outputs
* `evaluation/results.csv`: Machine-readable results with per-mode summary and row-by-row query telemetry.
* `evaluation/report.md`: Human-readable Markdown summary matrix and findings.
