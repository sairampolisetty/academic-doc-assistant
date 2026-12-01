# 🎬 Live Demo Script — Academic Document Assistant

> **Positioning:** *Auditability-first Hybrid RAG for academic documents.*  
> **Setup:** Open [http://localhost:8501](http://localhost:8501), open the left sidebar, and click **Load Sample Paper** (`attention_mechanism_study.pdf`).

---

## Demo 1: Supported Factual Answer + Visual Page Evidence Highlight
- **Question:**  
  `What is the mathematical formulation of scaled dot-product attention and what convergence speedup does Scaled Cosine Attention achieve?`
- **Expected Behavior:**
  - **Answer Kept:** Returns a grounded answer citing `[Document: attention_mechanism_study.pdf, Page: 1]`, streamed into a buffer and verified *before* display.
  - **Claim Evidence Panel:** Expands to show `SUPPORTED` claims with verbatim evidence sentences from Page 1.
  - **Page Evidence Highlight:** Toggling **📄 View page evidence** renders Page 1 of `attention_mechanism_study.pdf` with amber highlight rectangles over the matching formula / `18.4%` convergence sentence.
  - **Audit Export:** Clicking **📥 Export Citation Audit (JSON)** downloads `citation_audit_report.json` with `status: "kept"`.

---

## Demo 2: Table-Value Question + Table Row Highlighting
- **Question:**  
  `According to Table 1, what BLEU score and speedup did Scaled Cosine Attention achieve?`
- **Expected Behavior:**
  - **Answer Kept:** Accurately reports BLEU `28.4` and speedup `1.18x` with `[Document: attention_mechanism_study.pdf, Page: 1]`.
  - **Claim Evidence Panel:** Displays `type: table` alongside the extracted Markdown table row (`| Scaled Cosine Attention | 28.4 | 1.18x | O(n^2 * d) |`).
  - **Page Evidence Highlight:** Toggling **📄 View page evidence** highlights the `Scaled Cosine Attention`, `28.4`, and `1.18x` cells directly inside Table 1 on Page 1.

---

## Demo 3: Unsupported Trap Question (Plausible External ML Detail)
- **Question:**  
  `What exact dropout rate and label smoothing epsilon did the attention study report for WMT14 French-to-English?`
- **Expected Behavior:**
  - **Claim Removed / Abstention:** Because French-to-English dropout/label smoothing is not in the uploaded 2-page PDF, unsupported claims are stripped and the system abstains with:  
    `I don't know — that information is not in the uploaded documents.`
  - **Abstention Reason:** Displays `🛡️ No supported evidence found in the uploaded documents.`
  - **Audit Export:** Shows `abstention_reason` populated and any filtered claims recorded with `status: "removed"`.

---

## Demo 4: Contradicted Numeric Question (False-Option Trap)
- **Question:**  
  `Did Scaled Cosine Attention achieve a BLEU score of 31.2 or 28.4 in Table 1?`
- **Expected Behavior:**
  - **Answer Kept (with False-Option Safety):** Correctly states that Scaled Cosine Attention achieved `28.4`, not `31.2` `[Document: attention_mechanism_study.pdf, Page: 1]`.
  - **Numeric Safety:** `extract_asserted_and_rejected_numbers()` treats `31.2` after `"not"` as a rejected option rather than a positive contradiction, while positively asserting `31.2` alone is caught as `CONTRADICTED` and removed.
  - **Page Evidence Highlight:** Highlights `28.4` in Table 1 on Page 1.

---

## Demo 5: Out-of-Document Question (Similarity Cutoff Guardrail)
- **Question:**  
  `Which national soccer team won the 1994 FIFA World Cup?`
- **Expected Behavior:**
  - **Abstention (`SIMILARITY_CUTOFF = 0.38`):** Top cosine similarity falls below `0.38`, so generation is blocked from inventing facts and returns:  
    `I don't know — that information is not in the uploaded documents.`
  - **Abstention Reason & Audit Export:** Shows `🛡️ No supported evidence found in the uploaded documents.` and exports cleanly with `abstention_reason` in `citation_audit_report.json` (zero API keys or secrets).
