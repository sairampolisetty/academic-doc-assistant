"""
Unit tests for Academic Document Assistant RAG engine, table extraction,
figure caption parsing, citation verification, abstention guardrails, and evaluation metrics.
"""

import os
import re
import sys
import unittest
from unittest.mock import patch
import numpy as np

# Ensure root directory is on PYTHONPATH
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import rag_engine
from rag_engine import (
    IDONTKNOW,
    SIMILARITY_CUTOFF,
    build_citation_audit_export,
    chunk_academic_pages,
    compute_cosine_similarity,
    recursive_split_text,
    render_page_with_highlight,
    rerank_candidates,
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

    def test_figure_caption_chunk_type(self):
        pages = [
            (
                1,
                "Introductory paragraph on model architecture.\n\n"
                "Figure 1: Training convergence loss curves comparing Scaled Cosine vs Dot-Product.\n\n"
                "Subsequent paragraph analyzing results.",
            )
        ]
        chunks, metas = chunk_academic_pages("study.pdf", pages, tables=[])
        fig_metas = [m for m in metas if m["chunk_type"] == "figure_caption"]
        self.assertGreaterEqual(len(fig_metas), 1)
        self.assertEqual(fig_metas[0]["figure_idx"], 1)
        self.assertEqual(fig_metas[0]["doc"], "study.pdf")
        self.assertEqual(fig_metas[0]["page"], 1)

    def test_reranker_fallback_label(self):
        candidates = [(0, 0.015, 0.8, 12.0), (1, 0.012, 0.7, 9.0)]
        chunks = ["Passage about scaled dot-product attention.", "Passage about Adam optimizer."]
        
        # When get_cross_encoder returns None, mode must report Lightweight Reranker Fallback
        with patch("rag_engine.get_cross_encoder", return_value=None):
            reranked, mode_str = rerank_candidates(
                query="What is scaled dot product?",
                candidates=candidates,
                chunks=chunks,
                top_k=2,
                use_reranker=True,
            )
            self.assertEqual(mode_str, "Dense + BM25 (RRF) + Lightweight Reranker Fallback")
            self.assertEqual(len(reranked), 2)

    def test_similarity_cutoff_consistency(self):
        # 1. Code constant source of truth
        self.assertEqual(SIMILARITY_CUTOFF, 0.38)

        # 2. Verify documentation and evaluate script reference 0.38 and do not conflict
        root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for fname in ["README.md", "HOW_IT_WORKS.md", "evaluate.py", "app.py"]:
            fpath = os.path.join(root_dir, fname)
            if os.path.exists(fpath):
                with open(fpath, "r", encoding="utf-8") as f:
                    content = f.read()
                # Check for obsolete 0.40 cutoff claims in text
                self.assertNotIn("cosine >= 0.40", content, f"{fname} has obsolete cutoff 0.40")
                self.assertNotIn("cosine < 0.40", content, f"{fname} has obsolete cutoff 0.40")
                self.assertNotIn("top_cosine < 0.65", content, f"{fname} has obsolete cutoff 0.65")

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

        self.assertTrue(
            verified_text == IDONTKNOW or "not in the uploaded documents" in verified_text
        )

    def test_granular_citation_metrics(self):
        metas = [{"doc": "paper.pdf", "page": 1}, {"doc": "paper.pdf", "page": 2}]
        chunks = [
            "We propose Scaled Cosine Attention with 18.4% faster convergence on ImageNet.",
            "The model achieved a BLEU score of 28.4 on WMT 2014 translation.",
        ]
        answer = "Scaled Cosine Attention improves convergence by 18.4% on ImageNet [Document: paper.pdf, Page: 1]."
        c_format, c_valid, c_supp = evaluate.evaluate_citation_metrics(answer, metas, chunks)
        self.assertEqual(c_format, 1.0)
        self.assertEqual(c_valid, 1.0)
        self.assertEqual(c_supp, 1.0)

        # Unsupported claim with invented number
        fake_answer = "The model achieved an accuracy of 99.9% [Document: paper.pdf, Page: 1]."
        _, _, c_supp_fake = evaluate.evaluate_citation_metrics(fake_answer, metas, chunks)
        self.assertEqual(c_supp_fake, 0.0)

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
        metrics = evaluate.compute_retrieval_metrics(hits, metas, ground_truth_doc="test.pdf", ground_truth_page=2, top_k=3)
        self.assertEqual(metrics["recall_at_k"], 1.0)
        self.assertEqual(metrics["mrr"], 0.5)
        self.assertEqual(metrics["precision_at_1"], 0.0)

        # Target page 1 is at rank 1
        metrics_p1 = evaluate.compute_retrieval_metrics(hits, metas, ground_truth_doc="test.pdf", ground_truth_page=1, top_k=3)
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

    def test_contradicted_numeric_claim_removed(self):
        retrieved = [
            (
                "Scaled Cosine Attention achieved a BLEU score of 28.4 on WMT 2014.",
                {"doc": "study.pdf", "page": 1, "chunk_type": "text"},
                0.9,
            )
        ]
        # Claim alters 28.4 -> 31.2
        answer = "Scaled Cosine Attention achieved a BLEU score of 31.2 on WMT 2014 [Document: study.pdf, Page: 1]."
        verified_text, is_valid, metrics = verify_and_filter_citations(
            answer, retrieved, ["study.pdf"], use_semantic=False
        )
        self.assertFalse(is_valid)
        self.assertEqual(verified_text, IDONTKNOW)
        self.assertGreater(metrics["contradiction_rate"], 0.0)

    def test_unsupported_claim_removed_while_supported_stays(self):
        retrieved = [
            (
                "ResNet-50 Bottleneck has a Top-1 error of 22.8% and requires 4.1 x 10^9 FLOPs.",
                {"doc": "resnet.pdf", "page": 1, "chunk_type": "text"},
                0.9,
            )
        ]
        answer = (
            "ResNet-50 Bottleneck has a Top-1 error of 22.8% [Document: resnet.pdf, Page: 1]. "
            "It was also trained on quantum TPU pods in 2029 [Document: resnet.pdf, Page: 1]."
        )
        verified_text, is_valid, metrics = verify_and_filter_citations(
            answer, retrieved, ["resnet.pdf"], use_semantic=False
        )
        self.assertTrue(is_valid)
        self.assertIn("22.8%", verified_text)
        self.assertNotIn("quantum TPU", verified_text)
        self.assertEqual(len(metrics["evidences"]), 1)
        self.assertEqual(metrics["evidences"][0]["support_label"], "SUPPORTED")

    def test_partially_supported_claim_reduced_safely(self):
        retrieved = [
            (
                "Adam uses default hyperparameters alpha = 0.001 and beta_1 = 0.9.",
                {"doc": "adam.pdf", "page": 1, "chunk_type": "text"},
                0.9,
            )
        ]
        answer = "Adam uses alpha = 0.001 and is guaranteed to beat every optimizer on Earth [Document: adam.pdf, Page: 1]."
        first_out = [
            {
                "idx": 0,
                "label": "PARTIALLY_SUPPORTED",
                "confidence": 0.72,
                "evidence_quote": "Adam uses default hyperparameters alpha = 0.001 and beta_1 = 0.9.",
                "supported_rewrite": "Adam uses alpha = 0.001 [Document: adam.pdf, Page: 1].",
            }
        ]
        second_out = [
            {
                "idx": 0,
                "label": "SUPPORTED",
                "confidence": 0.95,
                "evidence_quote": "Adam uses default hyperparameters alpha = 0.001 and beta_1 = 0.9.",
                "supported_rewrite": None,
            }
        ]
        with patch("rag_engine._semantic_verify_batch_gemini", side_effect=[first_out, second_out]):
            verified_text, is_valid, metrics = verify_and_filter_citations(
                answer, retrieved, ["adam.pdf"], api_key="dummy-key", use_semantic=True
            )
        self.assertTrue(is_valid)
        self.assertIn("alpha = 0.001", verified_text)
        self.assertNotIn("every optimizer on Earth", verified_text)
        self.assertEqual(metrics["verification_mode"], "semantic_gemini")
        self.assertEqual(metrics["support_counts"]["PARTIALLY_SUPPORTED"], 1)

    def test_table_row_evidence_extraction_and_table_trap(self):
        table_md = (
            "| Model | Top-1 Error | FLOPs |\n"
            "| --- | --- | --- |\n"
            "| VGG-19 | 27.3% | 19.6e9 |\n"
            "| ResNet-152 | 21.4% | 11.3e9 |"
        )
        retrieved = [(table_md, {"doc": "resnet.pdf", "page": 1, "chunk_type": "table"}, 0.92)]

        # Valid table claim
        good_ans = "ResNet-152 achieved a Top-1 Error of 21.4% [Document: resnet.pdf, Page: 1]."
        verified_good, is_valid_good, metrics_good = verify_and_filter_citations(
            good_ans, retrieved, ["resnet.pdf"], use_semantic=False
        )
        self.assertTrue(is_valid_good)
        self.assertEqual(metrics_good["evidences"][0]["chunk_type"], "table")
        self.assertIn("ResNet-152", metrics_good["evidences"][0]["evidence_text"])
        self.assertIn("21.4%", metrics_good["evidences"][0]["evidence_text"])

        # Table trap: swaps VGG-19 with ResNet-152's 21.4% value
        trap_ans = "VGG-19 achieved a Top-1 Error of 21.4% [Document: resnet.pdf, Page: 1]."
        verified_trap, is_valid_trap, metrics_trap = verify_and_filter_citations(
            trap_ans, retrieved, ["resnet.pdf"], use_semantic=False
        )
        self.assertFalse(is_valid_trap)
        self.assertEqual(verified_trap, IDONTKNOW)
        self.assertGreater(metrics_trap["contradiction_rate"], 0.0)

    def test_abstention_when_all_claims_unsupported(self):
        retrieved = [
            (
                "DDPM uses a U-Net architecture for reverse denoising.",
                {"doc": "ddpm.pdf", "page": 1, "chunk_type": "text"},
                0.85,
            )
        ]
        answer = "The stock market closed higher on Friday due to tech earnings [Document: ddpm.pdf, Page: 1]."
        verified_text, is_valid, metrics = verify_and_filter_citations(
            answer, retrieved, ["ddpm.pdf"], use_semantic=False
        )
        self.assertFalse(is_valid)
        self.assertEqual(verified_text, IDONTKNOW)
        self.assertTrue(metrics.get("abstained"))
        self.assertIn("No supported evidence", metrics.get("abstention_reason", ""))

    def test_lexical_fallback_label_when_semantic_unavailable(self):
        retrieved = [
            (
                "Layer Normalization was introduced by Ba et al. in 2016.",
                {"doc": "study.pdf", "page": 2, "chunk_type": "text"},
                0.9,
            )
        ]
        answer = "Layer Normalization was introduced by Ba et al. in 2016 [Document: study.pdf, Page: 2]."
        # Without API key, semantic verification is unavailable -> lexical_fallback
        verified_text, is_valid, metrics = verify_and_filter_citations(
            answer, retrieved, ["study.pdf"], api_key=None, use_semantic=True
        )
        self.assertTrue(is_valid)
        self.assertEqual(metrics["verification_mode"], "lexical_fallback")

    def test_semantic_citation_quality_evaluator(self):
        metas = [{"doc": "paper.pdf", "page": 1}]
        chunks = ["DDPM achieved an FID score of 3.17 on CIFAR-10."]
        trap = "DDPM achieved an FID score of 5.17 on CIFAR-10 [Document: paper.pdf, Page: 1]."
        res = evaluate.evaluate_semantic_citation_quality(trap, metas, chunks, use_semantic=False)
        self.assertEqual(res["citation_format_compliance"], 1.0)
        self.assertEqual(res["cited_page_validity"], 1.0)
        self.assertEqual(res["claim_support_accuracy"], 0.0)
        self.assertEqual(res["contradiction_rate"], 1.0)

    def test_app_buffers_stream_before_display(self):
        root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root_dir, "app.py"), "r", encoding="utf-8") as f:
            app_src = f.read()
        self.assertNotIn("st.write_stream", app_src)
        idx_verify = app_src.find("verify_and_filter_citations(")
        idx_display = app_src.find("st.markdown(final_answer)")
        self.assertGreater(idx_verify, 0)
        self.assertGreater(idx_display, idx_verify)

    def test_partially_supported_rewrite_fails_recheck_and_is_removed(self):
        retrieved = [
            (
                "Adam uses default hyperparameters alpha = 0.001 and beta_1 = 0.9.",
                {"doc": "adam.pdf", "page": 1, "chunk_type": "text"},
                0.9,
            )
        ]
        answer = "Adam uses alpha = 0.001 and converges faster than every optimizer [Document: adam.pdf, Page: 1]."
        first_out = [
            {
                "idx": 0,
                "label": "PARTIALLY_SUPPORTED",
                "confidence": 0.7,
                "evidence_quote": "Adam uses default hyperparameters alpha = 0.001 and beta_1 = 0.9.",
                "supported_rewrite": "Adam uses alpha = 0.001 and converges faster [Document: adam.pdf, Page: 1].",
            }
        ]
        # Second pass catches the remaining unsupported 'converges faster' detail
        second_out = [
            {
                "idx": 0,
                "label": "UNSUPPORTED",
                "confidence": 0.3,
                "evidence_quote": "Adam uses default hyperparameters alpha = 0.001 and beta_1 = 0.9.",
                "supported_rewrite": None,
            }
        ]
        with patch("rag_engine._semantic_verify_batch_gemini", side_effect=[first_out, second_out]):
            verified_text, is_valid, _ = verify_and_filter_citations(
                answer, retrieved, ["adam.pdf"], api_key="dummy-key", use_semantic=True
            )
        self.assertFalse(is_valid)
        self.assertEqual(verified_text, IDONTKNOW)

    def test_uncited_claim_high_overlap_wrong_meaning_not_autocited(self):
        retrieved = [
            (
                "Scaled Cosine Attention improves convergence speed by 18.4% on ImageNet-1K.",
                {"doc": "study.pdf", "page": 1, "chunk_type": "text"},
                0.9,
            )
        ]
        # High lexical overlap ('Scaled', 'Cosine', 'Attention', 'convergence', 'speed', '18.4%', 'ImageNet-1K')
        # but wrong meaning / uncited
        answer = "Scaled Cosine Attention harms convergence speed by 18.4% on ImageNet-1K."
        mock_sem = [
            {
                "idx": 0,
                "label": "CONTRADICTED",
                "confidence": 0.95,
                "evidence_quote": "Scaled Cosine Attention improves convergence speed by 18.4% on ImageNet-1K.",
                "supported_rewrite": None,
            }
        ]
        with patch("rag_engine._semantic_verify_batch_gemini", return_value=mock_sem):
            verified_text, is_valid, metrics = verify_and_filter_citations(
                answer, retrieved, ["study.pdf"], api_key="dummy-key", use_semantic=True
            )
        self.assertFalse(is_valid)
        self.assertEqual(verified_text, IDONTKNOW)
        self.assertEqual(metrics["support_counts"]["CONTRADICTED"], 1)

    def test_numeric_false_option_handling(self):
        attn_ret = [
            (
                "In Table 1, Scaled Cosine Attention achieved a BLEU score of 28.4.",
                {"doc": "attention_mechanism_study.pdf", "page": 1, "chunk_type": "table"},
                0.92,
            )
        ]
        # 1. Rejected false option should stay supported
        good_neg = "Scaled Cosine Attention achieved 28.4, not 31.2 [Document: attention_mechanism_study.pdf, Page: 1]."
        v1, ok1, _ = verify_and_filter_citations(
            good_neg, attn_ret, ["attention_mechanism_study.pdf"], use_semantic=False
        )
        self.assertTrue(ok1)
        self.assertIn("28.4", v1)

        # 2. Positively asserting wrong number should be contradicted/removed
        bad_pos = "Scaled Cosine Attention achieved 31.2 [Document: attention_mechanism_study.pdf, Page: 1]."
        v2, ok2, m2 = verify_and_filter_citations(
            bad_pos, attn_ret, ["attention_mechanism_study.pdf"], use_semantic=False
        )
        self.assertFalse(ok2)
        self.assertEqual(v2, IDONTKNOW)
        self.assertGreater(m2["contradiction_rate"], 0.0)

        # 3. DDPM false option check
        ddpm_ret = [
            (
                "DDPM achieved a state-of-the-art FID score of 3.17 on CIFAR-10.",
                {"doc": "diffusion_generative_models.pdf", "page": 1, "chunk_type": "text"},
                0.91,
            )
        ]
        good_ddpm = "DDPM reports an FID score of 3.17, not 5.17 [Document: diffusion_generative_models.pdf, Page: 1]."
        v3, ok3, _ = verify_and_filter_citations(
            good_ddpm, ddpm_ret, ["diffusion_generative_models.pdf"], use_semantic=False
        )
        self.assertTrue(ok3)
        self.assertIn("3.17", v3)

    def test_partial_semantic_batch_reports_mixed_fallback_mode(self):
        retrieved = [
            (
                "Scaled Cosine Attention achieved 28.4 BLEU. Adam uses beta_1 = 0.9.",
                {"doc": "study.pdf", "page": 1, "chunk_type": "text"},
                0.9,
            )
        ]
        answer = (
            "Scaled Cosine Attention achieved 28.4 BLEU [Document: study.pdf, Page: 1]. "
            "Adam uses beta_1 = 0.9 [Document: study.pdf, Page: 1]."
        )
        # Semantic output returns verdict ONLY for idx 0, missing idx 1
        partial_sem = [
            {
                "idx": 0,
                "label": "SUPPORTED",
                "confidence": 0.96,
                "evidence_quote": "Scaled Cosine Attention achieved 28.4 BLEU.",
                "supported_rewrite": None,
            }
        ]
        with patch("rag_engine._semantic_verify_batch_gemini", return_value=partial_sem):
            verified_text, is_valid, metrics = verify_and_filter_citations(
                answer, retrieved, ["study.pdf"], api_key="dummy-key", use_semantic=True
            )
        self.assertTrue(is_valid)
        self.assertEqual(metrics["verification_mode"], "semantic_gemini_with_lexical_fallback")
        self.assertEqual(metrics["per_claim_modes"][0], "semantic_gemini")
        self.assertEqual(metrics["per_claim_modes"][1], "lexical_fallback")

    def test_page_rendering_and_evidence_highlight_found(self):
        root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        sample_pdf = os.path.join(root_dir, "sample_docs", "attention_mechanism_study.pdf")
        self.assertTrue(os.path.exists(sample_pdf))

        # Text evidence found & highlighted
        res_text = render_page_with_highlight(
            sample_pdf,
            page_num=1,
            evidence_text="Scaled Cosine Attention",
            chunk_type="text",
        )
        self.assertTrue(res_text["ok"])
        self.assertTrue(res_text["highlighted"])
        self.assertGreaterEqual(res_text["match_count"], 1)
        self.assertTrue(res_text["image_bytes"].startswith(b"\x89PNG"))

        # Table evidence found & highlighted
        res_table = render_page_with_highlight(
            sample_pdf,
            page_num=1,
            evidence_text="| Model | BLEU | Speedup | -> | Scaled Cosine Attention | 28.4 | 1.18x |",
            chunk_type="table",
        )
        self.assertTrue(res_table["ok"])
        self.assertTrue(res_table["highlighted"])
        self.assertGreaterEqual(res_table["match_count"], 1)

    def test_page_rendering_evidence_not_found_fallback(self):
        root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        sample_pdf = os.path.join(root_dir, "sample_docs", "attention_mechanism_study.pdf")
        res = render_page_with_highlight(
            sample_pdf,
            page_num=1,
            evidence_text="This completely nonexistent phrase xyzzy98765 is nowhere on page 1.",
            chunk_type="text",
        )
        self.assertTrue(res["ok"])
        self.assertFalse(res["highlighted"])
        self.assertEqual(res["match_count"], 0)
        self.assertEqual(res["message"], "Highlight not found on page. Showing page and extracted evidence only.")
        self.assertTrue(res["image_bytes"].startswith(b"\x89PNG"))

    def test_page_rendering_missing_pdf_fallback(self):
        res_none = render_page_with_highlight(None, page_num=1, evidence_text="test")
        self.assertFalse(res_none["ok"])
        self.assertIsNone(res_none["image_bytes"])

        res_missing = render_page_with_highlight("nonexistent_file_12345.pdf", page_num=1, evidence_text="test")
        self.assertFalse(res_missing["ok"])
        self.assertIsNone(res_missing["image_bytes"])

    def test_citation_audit_export_fields(self):
        retrieved = [
            (
                "Scaled Cosine Attention achieved a BLEU score of 28.4.",
                {"doc": "study.pdf", "page": 1, "chunk_type": "table"},
                0.9,
            )
        ]
        answer = (
            "Scaled Cosine Attention achieved a BLEU score of 28.4 [Document: study.pdf, Page: 1]. "
            "Brazil won the 1994 FIFA World Cup [Document: study.pdf, Page: 1]."
        )
        verified_text, _, stats = verify_and_filter_citations(
            answer, retrieved, ["study.pdf"], use_semantic=False
        )
        audit = build_citation_audit_export(
            question="What BLEU score did Scaled Cosine Attention achieve?",
            final_answer=verified_text,
            audit_claims=stats["audit_claims"],
            verification_mode=stats["verification_mode"],
            abstention_reason=stats.get("abstention_reason"),
        )
        self.assertEqual(audit["question"], "What BLEU score did Scaled Cosine Attention achieve?")
        self.assertEqual(audit["final_answer"], verified_text)
        self.assertEqual(audit["kept_claims"], 1)
        self.assertEqual(audit["removed_claims"], 1)
        self.assertEqual(len(audit["claims"]), 2)
        for c in audit["claims"]:
            for req_key in (
                "claim",
                "citation",
                "evidence_text",
                "page_number",
                "verifier_label",
                "verification_mode",
                "status",
            ):
                self.assertIn(req_key, c)
        self.assertNotIn("api_key", str(audit).lower())

    def test_gold_claim_set_schema_and_source_evidence(self):
        import json
        root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        gold_path = os.path.join(root_dir, "evaluation", "claim_verification_gold.json")
        self.assertTrue(os.path.exists(gold_path))
        with open(gold_path, "r", encoding="utf-8") as f:
            items = json.load(f)

        self.assertGreaterEqual(len(items), 50)
        required_keys = {"claim", "document", "page", "evidence_text", "expected_label", "chunk_type", "notes"}
        valid_labels = {"SUPPORTED", "PARTIALLY_SUPPORTED", "CONTRADICTED", "UNSUPPORTED"}
        seen_labels = set()

        # Cache extracted PDF text per document
        doc_cache = {}
        for it in items:
            for rk in required_keys:
                self.assertIn(rk, it, f"Missing {rk} in {it.get('id')}")
            self.assertIn(it["expected_label"], valid_labels)
            seen_labels.add(it["expected_label"])

            doc_name = it["document"]
            pdf_path = os.path.join(root_dir, "sample_docs", doc_name)
            self.assertTrue(os.path.exists(pdf_path), f"Missing sample PDF: {doc_name}")
            if doc_name not in doc_cache:
                pages, tables = rag_engine.extract_document_content(pdf_path)
                doc_cache[doc_name] = (
                    " ".join(t for _, t in pages).lower()
                    + " "
                    + " ".join(md for _, md, _ in tables).lower()
                )
            # For table evidence formatted as 'header -> row', verify the row part is in extracted text
            ev_check = it["evidence_text"].split("->")[-1].strip().lower()
            # Normalize whitespace
            norm_ev = " ".join(ev_check.split())
            norm_doc = " ".join(doc_cache[doc_name].split())
            self.assertIn(norm_ev[:40], norm_doc, f"Evidence not found in {doc_name}: {it['id']}")

        self.assertEqual(seen_labels, valid_labels)

    def test_auditability_metrics_and_false_supported_calculation(self):
        records = [
            {"expected_label": "SUPPORTED", "predicted_label": "SUPPORTED", "kept": True, "page_accurate": True},
            {"expected_label": "SUPPORTED", "predicted_label": "UNSUPPORTED", "kept": False, "page_accurate": False},
            {"expected_label": "CONTRADICTED", "predicted_label": "SUPPORTED", "kept": True, "page_accurate": True},
            {"expected_label": "UNSUPPORTED", "predicted_label": "UNSUPPORTED", "kept": False, "page_accurate": False},
        ]
        m = evaluate.compute_auditability_metrics_from_records(records)
        self.assertAlmostEqual(m["verifier_accuracy"], 0.5, places=4)
        self.assertAlmostEqual(m["false_supported_rate"], 0.5, places=4)
        self.assertAlmostEqual(m["false_removed_rate"], 0.5, places=4)
        self.assertAlmostEqual(m["citation_page_accuracy"], 1.0, places=4)
        self.assertAlmostEqual(m["unsupported_claim_removal_rate"], 0.5, places=4)

    def test_highlight_success_rate_on_gold_subset(self):
        root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        sample_dir = os.path.join(root_dir, "sample_docs")
        subset = [
            {
                "document": "attention_mechanism_study.pdf",
                "page": 1,
                "evidence_text": "Our proposed Scaled Cosine Attention improves convergence speed by 18.4% on ImageNet-1K.",
                "expected_label": "SUPPORTED",
                "chunk_type": "text",
            },
            {
                "document": "attention_mechanism_study.pdf",
                "page": 1,
                "evidence_text": "| Model Architecture | BLEU Score | Speedup | Complexity | -> | Scaled Cosine Attention | 28.4 | 1.18x | O(n^2 * d) |",
                "expected_label": "SUPPORTED",
                "chunk_type": "table",
            },
        ]
        hl = evaluate.evaluate_highlight_success_rate(subset, corpus_dir=sample_dir)
        self.assertEqual(hl["total"], 2)
        self.assertEqual(hl["highlighted"], 2)
        self.assertEqual(hl["highlight_success_rate"], 1.0)

    def test_recent_chats_one_item_per_conversation_and_new_chat(self):
        import app as app_mod

        state = {
            "chat_sessions": [],
            "current_chat_id": "chat_1",
            "messages": [],
            "pending_prompt": None,
            "current_prompt": None,
            "is_generating": False,
        }
        # Ask 3 questions in the same conversation
        for q_num in range(1, 4):
            state["messages"].append({"role": "user", "content": f"Question {q_num} about attention"})
            app_mod.upsert_chat_session(
                state["chat_sessions"], state["current_chat_id"], state["messages"], ["attention_mechanism_study.pdf"]
            )
            state["messages"].append({"role": "assistant", "content": f"Answer {q_num}"})
            app_mod.upsert_chat_session(
                state["chat_sessions"], state["current_chat_id"], state["messages"], ["attention_mechanism_study.pdf"]
            )

        self.assertEqual(len(state["chat_sessions"]), 1)
        self.assertEqual(state["chat_sessions"][0]["title"], "Question 1 about attention")
        self.assertEqual(len(state["chat_sessions"][0]["messages"]), 6)

        # Click New Chat: should NOT add empty chat to Recent Chats yet
        app_mod.start_new_chat_state(state)
        app_mod.upsert_chat_session(state["chat_sessions"], state["current_chat_id"], state["messages"], [])
        self.assertEqual(len(state["chat_sessions"]), 1)

        # Ask 1 question in the new chat -> Recent Chats shows 2 conversations total
        state["messages"].append({"role": "user", "content": "Second conversation question"})
        app_mod.upsert_chat_session(state["chat_sessions"], state["current_chat_id"], state["messages"], [])
        self.assertEqual(len(state["chat_sessions"]), 2)

        # Switch back to first conversation
        switched = app_mod.switch_to_chat_state(state, "chat_1")
        self.assertTrue(switched)
        self.assertEqual(len(state["messages"]), 6)

    def test_ui_palette_and_no_emojis_or_gradients(self):
        root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root_dir, "app.py"), "r", encoding="utf-8") as f:
            app_src = f.read()
        for hex_col in ("#212121", "#171717", "#2F2F2F", "#3A3A3A", "#F5F1E8", "#A8A29E", "#D6C7A8"):
            self.assertIn(hex_col, app_src)
        for banned in ("#7c5ef5", "#a78bfa", "#4f46e5", "#6366f1", "#4e8df5", "linear-gradient"):
            self.assertNotIn(banned.lower(), app_src.lower())
        for emoji in ("🎓", "➕", "📄", "📁", "💬", "⚙️", "🗑️", "🛡️", "📥", "⚡", "📊", "📌", "📐", "✨"):
            self.assertNotIn(emoji, app_src)


if __name__ == "__main__":
    unittest.main()
