"""
Unit tests for Academic Document Assistant RAG engine, table extraction,
citation verification, abstention guardrails, and evaluation metrics.
"""

import os
import sys
import unittest
import numpy as np

# Ensure root directory is on PYTHONPATH
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import rag_engine
from rag_engine import (
    IDONTKNOW,
    SIMILARITY_CUTOFF,
    chunk_academic_pages,
    compute_cosine_similarity,
    recursive_split_text,
    table_to_markdown,
    verify_and_filter_citations,
)
import evaluate


class TestRAGEngine(unittest.TestCase):
    def test_recursive_split_text_respects_boundaries(self):
        text = "First sentence. Second sentence with detail.\n\nNew paragraph here."
        chunks = recursive_split_text(text, max_chunk_size=40, overlap=10)
        self.assertGreater(len(chunks), 1)
        for c in chunks:
            self.assertLessEqual(len(c), 50)

    def test_table_to_markdown(self):
        raw_table = [
            ["Model", "BLEU", "Speedup"],
            ["Scaled Cosine", "28.4", "3.5x"],
            ["Additive", "27.8", "1.0x"],
        ]
        md = table_to_markdown(raw_table)
        self.assertIn("| Model | BLEU | Speedup |", md)
        self.assertIn("| --- | --- | --- |", md)
        self.assertIn("| Scaled Cosine | 28.4 | 3.5x |", md)

    def test_chunk_metadata_text_and_tables(self):
        pages = [(1, "This is page one text discussing attention."), (2, "This is page two text.")]
        tables = [(2, "| Model | BLEU |\n| --- | --- |\n| A | 25 |", 1)]
        chunks, metas = chunk_academic_pages("paper.pdf", pages, tables=tables, chunk_size=400)

        self.assertGreater(len(chunks), 2)
        # Check text chunk metadata
        text_metas = [m for m in metas if m["chunk_type"] == "text"]
        self.assertTrue(len(text_metas) >= 2)
        self.assertEqual(text_metas[0]["doc"], "paper.pdf")
        self.assertIn("chunk_id", text_metas[0])

        # Check table chunk metadata
        table_metas = [m for m in metas if m["chunk_type"] == "table"]
        self.assertEqual(len(table_metas), 1)
        self.assertEqual(table_metas[0]["page"], 2)
        self.assertEqual(table_metas[0]["table_idx"], 1)
        self.assertEqual(table_metas[0]["doc"], "paper.pdf")

    def test_citation_verification_supported(self):
        retrieved = [
            (
                "Scaled Dot-Product Attention achieved a BLEU score of 28.4 on English-to-German.",
                {"doc": "study.pdf", "page": 2, "chunk_type": "table"},
                0.9,
            )
        ]
        answer = "Scaled Dot-Product Attention achieved a BLEU score of 28.4 [Document: study.pdf, Page: 2]."
        verified_text, is_valid, metrics = verify_and_filter_citations(answer, retrieved, ["study.pdf"])

        self.assertTrue(is_valid)
        self.assertIn("[Document: study.pdf, Page: 2]", verified_text)
        self.assertEqual(metrics["citation_accuracy"], 1.0)

    def test_citation_verification_abstains_on_unsupported(self):
        retrieved = [
            (
                "The model uses the Adam optimizer with beta_1 = 0.9 and beta_2 = 0.98.",
                {"doc": "study.pdf", "page": 1, "chunk_type": "text"},
                0.8,
            )
        ]
        # Fabricated claim about soccer world cup
        answer = "Brazil won the 1994 FIFA World Cup soccer championship [Document: study.pdf, Page: 1]."
        verified_text, is_valid, metrics = verify_and_filter_citations(answer, retrieved, ["study.pdf"])

        # Should abstain or filter out the completely ungrounded claim
        self.assertTrue(
            verified_text == IDONTKNOW or "not in the uploaded documents" in verified_text
        )

    def test_cosine_similarity_computation(self):
        q = np.array([1.0, 0.0], dtype=np.float32)
        mat = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], dtype=np.float32)
        sims = compute_cosine_similarity(q, mat)
        self.assertAlmostEqual(sims[0], 1.0, places=4)
        self.assertAlmostEqual(sims[1], 0.0, places=4)
        self.assertAlmostEqual(sims[2], -1.0, places=4)

    def test_retrieval_metrics_mrr_and_recall(self):
        hits = [(0, 0.9, 0.9, 0.0), (1, 0.8, 0.8, 0.0), (2, 0.7, 0.7, 0.0)]
        metas = [
            {"page": 1, "doc": "test.pdf"},
            {"page": 2, "doc": "test.pdf"},
            {"page": 3, "doc": "test.pdf"},
        ]
        # Target page 2 is at rank 2
        metrics = evaluate.compute_retrieval_metrics(hits, metas, ground_truth_page=2, top_k=3)
        self.assertEqual(metrics["recall_at_k"], 1.0)
        self.assertEqual(metrics["mrr"], 0.5)
        self.assertEqual(metrics["precision_at_1"], 0.0)

        # Target page 1 is at rank 1
        metrics_p1 = evaluate.compute_retrieval_metrics(hits, metas, ground_truth_page=1, top_k=3)
        self.assertEqual(metrics_p1["recall_at_k"], 1.0)
        self.assertEqual(metrics_p1["mrr"], 1.0)
        self.assertEqual(metrics_p1["precision_at_1"], 1.0)

    def test_abstention_evaluation(self):
        self.assertEqual(evaluate.evaluate_abstention(IDONTKNOW, top_cosine=0.2), 1.0)
        self.assertEqual(
            evaluate.evaluate_abstention("I don't know — that information is not in the uploaded documents.", 0.2),
            1.0,
        )
        self.assertEqual(
            evaluate.evaluate_abstention("The answer is 42.", top_cosine=0.2, cutoff=SIMILARITY_CUTOFF),
            1.0,
        )
        self.assertEqual(
            evaluate.evaluate_abstention("The answer is 42.", top_cosine=0.85, cutoff=SIMILARITY_CUTOFF),
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
