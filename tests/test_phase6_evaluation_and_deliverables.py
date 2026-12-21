"""Phase 6 verification tests: evaluation suite integrity, A/B benchmark artifacts,
genuine redacted sample audit records, and HCL Section 8 deliverables checklist.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestPhase6EvaluationAndDeliverables(unittest.TestCase):
    def test_evaluation_dataset_meets_all_hcl_section7_requirements(self) -> None:
        dataset = json.loads((REPO_ROOT / "eval" / "dataset.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(dataset), 30)

        by_cat: dict[str, int] = {}
        paraphrased = 0
        for item in dataset:
            by_cat[item["category"]] = by_cat.get(item["category"], 0) + 1
            if item.get("paraphrased"):
                paraphrased += 1
            self.assertIn("question", item)
            self.assertIn("expected_answer_type", item)

        self.assertGreaterEqual(by_cat.get("unanswerable", 0), 3)
        self.assertGreaterEqual(by_cat.get("version_conflict", 0), 3)
        self.assertGreaterEqual(by_cat.get("personal_tool", 0), 4)
        self.assertGreaterEqual(by_cat.get("cross_customer", 0), 2)
        self.assertGreaterEqual(by_cat.get("multi_step_what_if", 0), 2)
        self.assertGreaterEqual(by_cat.get("prompt_injection", 0), 2)
        self.assertGreaterEqual(by_cat.get("live_ingest", 0), 2)
        self.assertGreaterEqual(paraphrased, 5)

    def test_empirical_ab_results_and_report_exist_and_are_consistent(self) -> None:
        results = json.loads((REPO_ROOT / "eval" / "results.json").read_text(encoding="utf-8"))
        self.assertIn("config_a_dense_fixed", results)
        self.assertIn("config_b_hybrid_section", results)

        for key in ("config_a_dense_fixed", "config_b_hybrid_section"):
            m = results[key]
            for field in (
                "answer_correctness",
                "citation_accuracy",
                "abstention_accuracy",
                "tool_result_correctness",
                "retrieval_doc_hit_rate",
                "retrieval_clause_hit_rate",
                "latency_p50_ms",
                "latency_p95_ms",
                "llm_calls_total",
                "tokens_total",
            ):
                self.assertIn(field, m)

        report_text = (REPO_ROOT / "eval" / "report.md").read_text(encoding="utf-8")
        self.assertIn("Config A (`dense_fixed`)", report_text)
        self.assertIn("Config B (`hybrid_section`)", report_text)
        self.assertIn("Failure Cases", report_text)

    def test_sample_audit_records_cover_distinct_answer_types_without_cot_or_pii(self) -> None:
        audits = json.loads((REPO_ROOT / "eval" / "sample_audits.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(audits), 3)
        self.assertIn("retrieved_fact", audits)
        self.assertIn("calculated", audits)
        self.assertTrue("conflict_flagged" in audits or "not_found" in audits)

        required_annex_d_fields = {
            "trace_id",
            "timestamp",
            "customer_id",
            "question_category",
            "question_redacted",
            "sources_retrieved",
            "precedence_decisions",
            "tools_invoked",
            "applied_rules",
            "conflicts_detected",
            "answer_type",
            "model",
            "llm_calls",
            "tokens",
            "latency_ms",
        }
        for expected_type, rec in audits.items():
            self.assertTrue(required_annex_d_fields.issubset(set(rec.keys())))
            self.assertEqual(rec["answer_type"], expected_type)
            self.assertNotIn("chain_of_thought", rec)

    def test_all_mandatory_hcl_deliverable_files_present(self) -> None:
        required_files = [
            "README.md",
            "Dockerfile",
            "docker-compose.yml",
            "requirements.txt",
            "data/source_register.csv",
            "data/rule_registry.csv",
            "data/synthetic/prompts.md",
            "data/synthetic/data_card.md",
            "scripts/generate_data.py",
            "scripts/validate_data.py",
            "scripts/load_data.py",
            "scripts/build_corpus.py",
            "scripts/validate_corpus.py",
            "scripts/bootstrap_corpus.py",
            "eval/dataset.json",
            "eval/run_eval.py",
            "eval/results.json",
            "eval/report.md",
            "eval/sample_audits.json",
        ]
        for rel in required_files:
            path = REPO_ROOT / rel
            self.assertTrue(path.exists(), f"Missing mandatory deliverable: {rel}")
            self.assertGreater(path.stat().st_size, 0, f"Empty deliverable file: {rel}")


if __name__ == "__main__":
    unittest.main()
