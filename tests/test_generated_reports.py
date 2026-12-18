from __future__ import annotations

import hashlib
import json
import math
import unittest
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
MANIFESTS = ROOT / "manifests"


def load_report(name: str) -> dict[str, Any]:
    value = json.loads((REPORTS / name).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise AssertionError(f"{name} must contain a JSON object")
    return value


def object_keys(value: Any) -> Iterable[str]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield key
            yield from object_keys(child)
    elif isinstance(value, list):
        for child in value:
            yield from object_keys(child)


@lru_cache(maxsize=None)
def binomial_harm_budget(n: int) -> int:
    """Largest k with P(Binomial(n, 1/400) <= k) <= 1/20, in exact integers (Issue #25)."""
    total, cumulative, best = 400**n, 0, -1
    for k in range(n + 1):
        cumulative += math.comb(n, k) * 399 ** (n - k)
        if 20 * cumulative > total:
            break
        best = k
    return best


def criteria_1_to_3(totals: dict[str, int], correct: int, errors: int) -> dict[str, bool]:
    """Issue #25's adoption criteria in integer form (harm rate, rescue/harm, RER)."""
    harm, rescue = totals["harm"], totals["rescue"]
    return {
        "harm_rate_at_most_0_25_percent": 400 * harm <= correct,
        "rescue_at_least_3x_harm": rescue >= 3 * harm,
        "rer_at_least_10_percent": 10 * (rescue - harm) >= errors,
    }


class GeneratedReportTests(unittest.TestCase):
    def test_verified_top32_snapshot_is_pinned_consistent_and_text_free(self) -> None:
        snapshot = json.loads(
            (MANIFESTS / "jawiki-research-top32-snapshot-verified.json").read_text(
                encoding="utf-8"
            )
        )
        source = json.loads(
            (MANIFESTS / "jawiki-tier-a-source-spans-verified.json").read_text(
                encoding="utf-8"
            )
        )
        dictionary = json.loads(
            (MANIFESTS / "system-dictionary-index-verified.json").read_text(
                encoding="utf-8"
            )
        )
        exporter_bytes = (MANIFESTS / "research-exporter-verified.json").read_bytes()

        self.assertEqual(snapshot["verification_status"], "verified")
        self.assertEqual(snapshot["record_count"], snapshot["request_record_count"])
        self.assertEqual(
            snapshot["record_count"],
            snapshot["search_exhausted_record_count"] + snapshot["truncated_record_count"],
        )
        self.assertEqual(snapshot["source_span_content_sha256"], source["content_sha256"])
        self.assertEqual(snapshot["source_span_extractor_git_sha"], source["extractor_git_sha"])
        self.assertEqual(
            snapshot["dictionary_index_content_sha256"], dictionary["content_sha256"]
        )
        self.assertEqual(snapshot["dictionary_indexer_git_sha"], dictionary["indexer_git_sha"])
        self.assertEqual(snapshot["dictionary_sha256"], dictionary["dictionary_sha256"])
        self.assertEqual(snapshot["sakura_input_head"], dictionary["sakura_input_head"])
        self.assertEqual(
            snapshot["exporter_identity_manifest_sha256"],
            hashlib.sha256(exporter_bytes).hexdigest(),
        )
        self.assertGreaterEqual(snapshot["reproduction_run_count"], 2)
        self.assertFalse(snapshot["raw_text_in_manifest"])
        forbidden = {"text", "surface", "reading", "candidate", "stable_id", "rows"}
        self.assertTrue(forbidden.isdisjoint(object_keys(snapshot)))

    def test_jawiki_local_artifact_report_is_pinned_and_text_free(self) -> None:
        report = load_report("jawiki-local-artifact-verification.json")

        self.assertEqual(report["status"], "local_artifact_verified")
        self.assertEqual(report["byte_size"], 4_827_732_824)
        self.assertEqual(report["official_md5"], "b51bab6d1cc23efddc4363e78b5526c6")
        self.assertEqual(
            report["official_sha1"], "6c917b51d6f6b53a34eaebcb2a675c0769054343"
        )
        self.assertEqual(
            report["local_sha256"],
            "4822a58b180fc0057ce6f64325f11c34fe6396fb5ed2e4a04eaf7a9658acc12d",
        )
        self.assertEqual(
            report["acquisition_git_sha"],
            "22f7ce953b6bb3480dbb2f16cb3b9b3089baa23f",
        )
        self.assertTrue(report["fresh_download_completed"])
        self.assertTrue(report["network_free_revalidation_passed"])
        self.assertFalse(report["partial_residue_present"])
        self.assertFalse(report["artifact_committed"])
        source_bytes = (
            ROOT / "manifests" / "jawiki-20260801-pages-articles-multistream.json"
        ).read_bytes()
        self.assertEqual(
            report["source_manifest"],
            {
                "byte_size": len(source_bytes),
                "sha256": hashlib.sha256(source_bytes).hexdigest(),
            },
        )
        forbidden = {"text", "surface", "reading", "local_path", "article"}
        self.assertTrue(forbidden.isdisjoint(object_keys(report)))

    def test_current_state_audit_is_pinned_and_consistent(self) -> None:
        audit = load_report("current-state-audit.json")

        self.assertEqual(
            audit["sakura_input"]["head"],
            "8e966dff456e4e7165e025f97c1f73327ff3f550",
        )
        self.assertTrue(audit["sakura_input"]["dirty"])
        self.assertEqual(audit["sakura_input"]["dirty_path_count"], 31)
        self.assertTrue(audit["all_artifact_checks_passed"])
        self.assertTrue(all(audit["checks"].values()))
        self.assertEqual(audit["dictionary"]["header"]["entry_count"], 472_825)
        self.assertEqual(
            audit["dictionary"]["categories"]["entry_count"], 472_825
        )

    def test_benchmark_contains_exactly_ten_thousand_text_free_runs(self) -> None:
        benchmark = load_report("current-tiny-benchmark.json")
        warm = benchmark["warm_worker_roundtrip"]
        buckets = warm["buckets"]

        self.assertEqual(benchmark["configuration"]["measured_warm_runs"], 10_000)
        self.assertEqual(warm["aggregate_latency"]["count"], 10_000)
        self.assertEqual(
            sum(bucket["latency"]["count"] for bucket in buckets.values()),
            10_000,
        )
        self.assertEqual(
            sum(bucket["outcomes"].get("success", 0) for bucket in buckets.values()),
            10_000,
        )
        self.assertFalse(benchmark["constraints"]["raw_candidate_text_recorded"])
        self.assertGreater(
            warm["memory"]["max_private_working_set_bytes"], 100 * 1024 * 1024
        )
        self.assertTrue(
            {"text", "surface", "candidate_text"}.isdisjoint(object_keys(benchmark))
        )

    def test_quality_summary_is_text_free_and_not_gate_evidence(self) -> None:
        summary = load_report("current-tiny-quality-summary.json")

        self.assertFalse(summary["gate_status"]["gate_a_b_eligible"])
        self.assertFalse(summary["gate_status"]["production_change_authorized"])
        self.assertEqual([run["mode"] for run in summary["runs"]], ["all-normal", "long"])
        for run in summary["runs"]:
            self.assertEqual(run["baseline"], {"evaluated": 600, "correct": 545})
            self.assertEqual(run["neural"]["correct"], 545)
            self.assertEqual(run["neural"]["applied"], 192)
            self.assertEqual(run["neural"]["fallback"], 408)
            self.assertEqual(run["comparisons"], {"wins": 0, "losses": 0, "ties": 600})
            self.assertFalse(run["raw_row_text_recorded_in_summary"])

        forbidden = {
            "rows",
            "id",
            "reading",
            "expected",
            "baseline_top1",
            "neural_top1",
            "candidate_text",
            "surface",
        }
        self.assertTrue(forbidden.isdisjoint(object_keys(summary)))

        audit_bytes = (REPORTS / "current-state-audit.json").read_bytes()
        self.assertEqual(
            summary["inputs"]["current_state_audit"]["sha256"],
            hashlib.sha256(audit_bytes).hexdigest(),
        )

    def test_teacher_audit_is_provenanced_text_free_and_fail_closed(self) -> None:
        report = load_report("issue-15-tier-a-teacher-audit-120.json")

        self.assertEqual(report["schema_version"], 2)
        self.assertEqual(report["report_kind"], "tier_a_audit_quality")
        self.assertEqual(report["reviewer_kind_counts"], {"ai_teacher": 120, "human": 0})
        self.assertEqual(report["valid_record_count"], 115)
        self.assertEqual(report["invalid_record_count"], 5)
        self.assertFalse(report["gate_a_human_audit_pass"])
        self.assertFalse(report["gate_a_owner_authorized_audit_pass"])
        self.assertFalse(report["checks"]["label_precision"])
        self.assertTrue(report["ai_teacher_authorized_by_owner"])
        self.assertFalse(report["raw_text_in_report"])
        self.assertTrue(
            {"text", "surface", "reading", "left_context", "note", "reviewer_id"}.isdisjoint(
                object_keys(report)
            )
        )

    def test_v4_owner_authorized_audit_is_complete_text_free_and_fails_gate(self) -> None:
        report = load_report("issue-15-tier-a-owner-authorized-audit-v4.json")

        self.assertEqual(report["schema_version"], 2)
        self.assertEqual(report["report_kind"], "tier_a_audit_quality")
        self.assertEqual(report["selected_record_count"], 3_487)
        self.assertEqual(report["completed_record_count"], 3_487)
        self.assertEqual(report["pending_record_count"], 0)
        self.assertEqual(report["valid_record_count"], 3_304)
        self.assertEqual(report["invalid_record_count"], 183)
        self.assertEqual(
            report["verdict_counts"],
            {
                "valid": 3_304,
                "wrong_reading": 15,
                "wrong_segmentation": 6,
                "wrong_gold_surface": 4,
                "ambiguous": 119,
                "extraction_noise": 39,
            },
        )
        self.assertEqual(report["reviewer_kind_counts"], {"ai_teacher": 3_487, "human": 0})
        self.assertEqual(
            report["queue_content_sha256"],
            "5843a969a050f19e897b0d0f8dc2c173d4fedb759bcc7b04ba142c8d9ffebaa2",
        )
        self.assertEqual(
            report["response_content_sha256"],
            "6e36955e6d678d0cc45d1997a233e670c1d372a1ae322fc807f1a70418c2f25b",
        )
        self.assertAlmostEqual(report["point_precision"], 0.9475193576139949)
        self.assertAlmostEqual(report["wilson_95_lower_bound"], 0.9396131571026306)
        self.assertTrue(report["checks"]["minimum_completed"])
        self.assertTrue(report["checks"]["minimum_final_holdout_valid"])
        self.assertTrue(report["checks"]["accepted_reviewer_provenance"])
        self.assertFalse(report["checks"]["label_precision"])
        self.assertTrue(report["ai_teacher_authorized_by_owner"])
        self.assertFalse(report["gate_a_human_audit_pass"])
        self.assertFalse(report["gate_a_owner_authorized_audit_pass"])
        self.assertFalse(report["raw_text_in_report"])
        self.assertTrue(
            {"text", "surface", "reading", "left_context", "note", "reviewer_id", "stable_id"}.isdisjoint(
                object_keys(report)
            )
        )

    def test_v5_gate_a_evidence_is_bound_aggregate_only_and_fails_closed(self) -> None:
        quality_path = REPORTS / "issue-15-tier-a-owner-authorized-audit-v5.json"
        quality_bytes = quality_path.read_bytes()
        quality = load_report("issue-15-tier-a-owner-authorized-audit-v5.json")
        evidence = load_report("issue-15-v5-admissibility-gate-a-evidence.json")

        self.assertEqual(quality["schema_version"], 2)
        self.assertEqual(quality["report_kind"], "tier_a_audit_quality")
        self.assertEqual(quality["selected_record_count"], 3_576)
        self.assertEqual(quality["completed_record_count"], 3_576)
        self.assertEqual(quality["pending_record_count"], 0)
        self.assertEqual(quality["valid_record_count"], 3_402)
        self.assertEqual(quality["invalid_record_count"], 174)
        self.assertEqual(
            quality["verdict_counts"],
            {
                "valid": 3_402,
                "ambiguous": 166,
                "wrong_reading": 0,
                "wrong_segmentation": 2,
                "wrong_gold_surface": 0,
                "extraction_noise": 6,
            },
        )
        self.assertEqual(quality["reviewer_kind_counts"], {"ai_teacher": 3_576, "human": 0})
        self.assertAlmostEqual(quality["point_precision"], 0.9513422818791947)
        self.assertAlmostEqual(quality["wilson_95_lower_bound"], 0.9437934216764428)
        self.assertTrue(quality["checks"]["minimum_completed"])
        self.assertTrue(quality["checks"]["minimum_final_holdout_valid"])
        self.assertTrue(quality["checks"]["accepted_reviewer_provenance"])
        self.assertFalse(quality["checks"]["label_precision"])
        self.assertTrue(quality["ai_teacher_authorized_by_owner"])
        self.assertFalse(quality["gate_a_human_audit_pass"])
        self.assertFalse(quality["gate_a_owner_authorized_audit_pass"])
        self.assertFalse(quality["raw_text_in_report"])

        self.assertEqual(
            set(evidence),
            {
                "schema_version",
                "report_kind",
                "status",
                "issue",
                "partition",
                "split",
                "audit_queue",
                "gate_a",
                "raw_text_in_report",
                "raw_stable_ids_in_report",
                "raw_notes_in_report",
            },
        )
        self.assertEqual(evidence["schema_version"], 1)
        self.assertEqual(evidence["report_kind"], "tier_a_v5_admissibility_gate_a_evidence")
        self.assertEqual(evidence["status"], "gate_a_failed")
        self.assertEqual(evidence["issue"], 15)

        partition = evidence["partition"]
        self.assertEqual(
            sum(bucket["record_count"] for bucket in partition["buckets"].values()),
            partition["source_dataset_record_count"],
        )
        for pass_evidence in partition["passes"].values():
            self.assertEqual(pass_evidence["record_count"], partition["source_dataset_record_count"])
            self.assertEqual(
                sum(pass_evidence["verdict_counts"].values()),
                pass_evidence["record_count"],
            )
        self.assertEqual(
            partition["buckets"]["eligible_unanimous_valid"]["record_count"],
            17_880,
        )
        self.assertFalse(partition["raw_text_in_report"])
        self.assertFalse(partition["raw_stable_ids_in_report"])
        self.assertFalse(partition["raw_notes_in_report"])

        split = evidence["split"]
        self.assertEqual(split["dataset_record_count"], 17_880)
        self.assertEqual(sum(split["counts"].values()), split["dataset_record_count"])
        self.assertAlmostEqual(sum(split["ratios"].values()), 1.0)
        self.assertEqual(split["seed"], 20260811)
        self.assertEqual(split["counts"]["final_holdout"], 3_576)
        self.assertTrue(all(value == 0 for value in split["cross_split_leakage"].values()))

        audit = evidence["audit_queue"]
        self.assertEqual(audit["seed"], 20260812)
        self.assertEqual(audit["dataset_record_count"], split["dataset_record_count"])
        self.assertEqual(audit["dataset_content_sha256"], split["dataset_content_sha256"])
        self.assertEqual(audit["record_count"], audit["final_holdout_count"])
        self.assertEqual(audit["record_count"], split["counts"]["final_holdout"])
        self.assertGreaterEqual(audit["record_count"], audit["minimum_sample_size"])
        self.assertFalse(audit["raw_text_in_manifest"])

        gate = evidence["gate_a"]
        self.assertEqual(gate["record_count"], audit["record_count"])
        self.assertEqual(gate["batch_size_limit"], 40)
        self.assertEqual(gate["batch_count"], 90)
        tracked_quality = gate["quality_report"]
        self.assertEqual(tracked_quality["file"], "reports/issue-15-tier-a-owner-authorized-audit-v5.json")
        self.assertEqual(tracked_quality["bytes"], len(quality_bytes))
        self.assertEqual(tracked_quality["sha256"], hashlib.sha256(quality_bytes).hexdigest())
        self.assertEqual(tracked_quality["completed_record_count"], quality["completed_record_count"])
        self.assertEqual(tracked_quality["pending_record_count"], quality["pending_record_count"])
        self.assertEqual(tracked_quality["valid_record_count"], quality["valid_record_count"])
        self.assertEqual(tracked_quality["invalid_record_count"], quality["invalid_record_count"])
        self.assertEqual(tracked_quality["point_precision"], quality["point_precision"])
        self.assertEqual(
            tracked_quality["wilson_95_lower_bound"], quality["wilson_95_lower_bound"]
        )
        self.assertFalse(tracked_quality["human_pass"])
        self.assertFalse(tracked_quality["owner_authorized_ai_pass"])
        self.assertEqual(quality["queue_content_sha256"], audit["content_sha256"])

        self.assertFalse(evidence["raw_text_in_report"])
        self.assertFalse(evidence["raw_stable_ids_in_report"])
        self.assertFalse(evidence["raw_notes_in_report"])
        forbidden = {
            "text",
            "surface",
            "reading",
            "left_context",
            "note",
            "reviewer_id",
            "stable_id",
            "rows",
        }
        self.assertTrue(forbidden.isdisjoint(object_keys(quality)))
        self.assertTrue(forbidden.isdisjoint(object_keys(evidence)))

    def test_v4_context_bound_local_evidence_matches_report(self) -> None:
        files = {
            "gate_a_queue_manifest_file_sha256": ROOT / "data/generated/tier-a-expanded-v4-a-audit-queue.manifest.json",
            "owner_calibration_import_report_file_sha256": ROOT / "data/generated/v4-owner-calibration-import.report.json",
            "owner_calibration_result_report_file_sha256": ROOT / "data/generated/v4-owner-calibration-result.report.json",
        }
        if not any(path.exists() for path in files.values()):
            self.skipTest("requires the local v4 audit and calibration evidence")
        evidence = load_report("issue-15-context-bound-ablation-v4.json")["evidence"]
        for field, path in files.items():
            self.assertEqual(evidence[field], hashlib.sha256(path.read_bytes()).hexdigest())

    def test_v4_context_bound_ablation_is_pinned_consistent_and_aggregate_only(self) -> None:
        report = load_report("issue-15-context-bound-ablation-v4.json")

        self.assertEqual(report["schema_version"], 1)
        self.assertEqual(report["report_kind"], "tier_a_context_bound_ablation")
        self.assertEqual(report["status"], "decision_recorded")
        self.assertEqual(report["issue"], 15)
        self.assertEqual(report["measured_at"], "2026-08-13")

        evidence_paths = {
            "source_span_manifest_file_sha256": MANIFESTS
            / "jawiki-tier-a-source-spans-expanded-v4-verified.json",
            "gate_a_quality_report_file_sha256": REPORTS
            / "issue-15-tier-a-owner-authorized-audit-v4.json",
        }
        pinned = {
            "gate_a_queue_manifest_file_sha256": "fc5d88f4613cbb086fc775bb3a12a7d5801bc2f45179de126617c1a4cdfbe60e",
            "owner_calibration_import_report_file_sha256": "9613cffcc0121d54f01ad439f2e05a65e84ed9f5e1f21cf7f0b9dad86402d552",
            "owner_calibration_result_report_file_sha256": "66d3a3d6ab7f7cf6690f2820ac3422d786b1249e45299873bf0683e49bd90f9f",
        }
        for field, path in evidence_paths.items():
            pinned[field] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.assertEqual(report["evidence"], pinned)

        context = report["context_contract"]
        self.assertEqual(context["adopted_left_context_max_unicode_scalars"], 64)
        self.assertEqual(context["current_production_transmitted_raw_context_bytes"], 0)
        self.assertEqual(context["dormant_session_context_max_utf8_bytes"], 256)
        self.assertEqual(
            context["current_sakura_input_head"],
            "8555bbcd5b1773dd7fff3780049528894fcea1b5",
        )
        self.assertEqual(
            context["dataset_pinned_sakura_input_head"],
            "8e966dff456e4e7165e025f97c1f73327ff3f550",
        )

        gate_a = report["gate_a_ambiguous_analysis"]
        self.assertEqual(gate_a["record_count"], 119)
        source_expansion = gate_a["same_paragraph_source_expansion"]
        self.assertEqual(
            source_expansion["additional_source_available_count"]
            + source_expansion["no_additional_source_available_count"],
            gate_a["record_count"],
        )
        self.assertEqual(source_expansion["expected_resolved_by_bound_increase_count"], 0)
        self.assertEqual(sum(gate_a["semantic_categories"].values()), gate_a["record_count"])
        lengths = gate_a["left_context_length"]
        self.assertEqual(
            lengths["below_current_bound_count"] + lengths["at_current_bound_count"],
            gate_a["record_count"],
        )
        self.assertLessEqual(lengths["empty_count"], lengths["at_most_8_count"])
        self.assertLessEqual(lengths["at_most_8_count"], lengths["below_current_bound_count"])

        calibration = report["owner_calibration_analysis"]
        self.assertEqual(calibration["reviewed_record_count"], 300)
        self.assertEqual(calibration["ambiguous_record_count"], 125)
        self.assertEqual(calibration["wrong_segmentation_record_count"], 31)
        self.assertLessEqual(
            calibration["ambiguous_left_context_length"]["at_current_bound_count"],
            calibration["ambiguous_record_count"],
        )

        self.assertFalse(report["decision"]["increase_left_context_bound"])
        self.assertEqual(
            report["decision"]["next_intervention"],
            "disjoint_source_pool_plus_historical_component_exclusion_plus_two_complete_blind_teacher_passes",
        )
        self.assertFalse(report["raw_text_in_report"])
        self.assertFalse(report["raw_stable_ids_in_report"])
        self.assertFalse(report["raw_notes_in_report"])
        self.assertTrue(
            {"text", "surface", "reading", "left_context", "note", "stable_id", "rows"}.isdisjoint(
                object_keys(report)
            )
        )

    def test_v5_source_reproduction_is_bound_identical_and_aggregate_only(self) -> None:
        report = load_report("issue-15-source-reproduction-v5-slot120.json")
        manifest_path = MANIFESTS / "jawiki-tier-a-source-spans-v5-slot120-verified.json"
        manifest_bytes = manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes)

        self.assertEqual(
            set(report),
            {
                "schema_version",
                "report_kind",
                "status",
                "issue",
                "source_span_manifest",
                "reproductions",
                "raw_text_in_report",
                "raw_stable_ids_in_report",
            },
        )
        self.assertEqual(report["schema_version"], 1)
        self.assertEqual(report["report_kind"], "jawiki_tier_a_source_span_reproduction")
        self.assertEqual(report["status"], "reproduced")
        self.assertEqual(report["issue"], 15)
        self.assertEqual(
            report["source_span_manifest"],
            {
                "file": "manifests/jawiki-tier-a-source-spans-v5-slot120-verified.json",
                "bytes": len(manifest_bytes),
                "sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            },
        )
        self.assertEqual(manifest["verification_status"], "verified")

        reproductions = report["reproductions"]
        self.assertEqual([item["label"] for item in reproductions], ["a", "b"])
        for item in reproductions:
            self.assertEqual(item["record_count"], manifest["record_count"])
            self.assertEqual(item["content_sha256"], manifest["content_sha256"])
            self.assertGreater(item["artifact_bytes"], 0)
            self.assertGreater(item["generation_report_bytes"], 0)
            self.assertRegex(item["generation_report_sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(
            {key: value for key, value in reproductions[0].items() if key != "label"},
            {key: value for key, value in reproductions[1].items() if key != "label"},
        )

        self.assertFalse(report["raw_text_in_report"])
        self.assertFalse(report["raw_stable_ids_in_report"])
        self.assertTrue(
            {
                "text",
                "surface",
                "reading",
                "left_context",
                "stable_id",
                "article",
                "paragraph",
                "rows",
                "notes",
            }.isdisjoint(object_keys(report))
        )

    def test_local_reranker_comparison_is_pinned_fair_and_research_only(self) -> None:
        path = REPORTS / "issue-19-local-reranker-benchmark.json"
        raw = path.read_bytes()
        report = json.loads(raw)
        self.assertEqual(
            raw,
            (
                json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                + "\n"
            ).encode("utf-8"),
        )
        self.assertEqual(report["schema_version"], 1)
        self.assertEqual(report["report_kind"], "local_japanese_reranker_comparison")
        self.assertEqual(report["status"], "research_only")
        self.assertEqual(
            report["benchmark"]["common_comparison_tasks"], ["JQaRARerankingLite"]
        )
        self.assertEqual(report["benchmark"]["quality_metric"], "NDCG@10")
        self.assertEqual(report["benchmark"]["quality_evaluator"], "mteb==2.4.2")

        models = {item["model"]["key"]: item for item in report["models"]}
        self.assertEqual(set(models), {"tiny", "xsmall"})
        self.assertEqual(models["tiny"]["quality"]["tasks"]["JQaRARerankingLite"], 0.64372)
        self.assertEqual(models["xsmall"]["quality"]["tasks"]["JQaRARerankingLite"], 0.73347)
        self.assertEqual(models["tiny"]["quality"]["tasks"]["JaCWIRRerankingLite"], 0.93423)
        self.assertNotIn("JaCWIRRerankingLite", models["xsmall"]["quality"]["tasks"])
        skipped = models["xsmall"]["quality"]["incomplete_tasks"]
        self.assertEqual(len(skipped), 1)
        self.assertEqual(skipped[0]["status"], "user_approved_skip_after_timeout")
        self.assertFalse(skipped[0]["score_reported"])

        comparison = report["common_task_comparison"]
        self.assertEqual(comparison["xsmall_minus_tiny_ndcg_at_10"], 0.08975)
        self.assertEqual(comparison["xsmall_over_tiny_p50_latency_ratio"], 2.960742)
        self.assertEqual(comparison["xsmall_over_tiny_p99_latency_ratio"], 4.032039)
        for model in models.values():
            self.assertEqual(model["latency_measured_runs"], 10_000)
            self.assertEqual(model["latency_failures"], 0)

        self.assertFalse(report["decision"]["sakura_input_improvement_proven"])
        self.assertFalse(report["decision"]["gate_b_evidence"])
        self.assertFalse(report["decision"]["production_change_authorized"])
        self.assertFalse(report["raw_text_in_report"])
        self.assertEqual(len(report["inputs"]), 4)
        for binding in report["inputs"]:
            self.assertGreater(binding["bytes"], 0)
            self.assertRegex(binding["sha256"], r"^[0-9a-f]{64}$")
        self.assertTrue(
            {
                "query",
                "document",
                "text",
                "surface",
                "reading",
                "left_context",
                "stable_id",
                "rows",
                "notes",
            }.isdisjoint(object_keys(report))
        )

    def test_research_tiny_export_is_bound_measured_and_fail_closed(self) -> None:
        manifest_path = MANIFESTS / "sakura-rerank-tiny-v1-research-prototype.json"
        report_path = REPORTS / "sakura-rerank-tiny-v1-research-prototype.json"
        manifest_raw = manifest_path.read_bytes()
        report_raw = report_path.read_bytes()
        manifest = json.loads(manifest_raw)
        report = json.loads(report_raw)
        for raw, value in ((manifest_raw, manifest), (report_raw, report)):
            self.assertEqual(
                raw,
                (
                    json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                    + "\n"
                ).encode("utf-8"),
            )
        self.assertEqual(manifest["status"], "research_only_gate_a_failed")
        self.assertEqual(manifest["parameter_count"], 1_861_377)
        self.assertFalse(manifest["data"]["final_holdout_used"])
        self.assertEqual(manifest["data"]["train_count"], 12_516)
        self.assertEqual(manifest["data"]["dev_count"], 1_788)
        implementation = manifest["implementation"]
        implementation_path = ROOT / implementation["file"]
        self.assertEqual(
            implementation["sha256"], hashlib.sha256(implementation_path.read_bytes()).hexdigest()
        )
        self.assertFalse(manifest["distribution_authorized"])
        self.assertEqual(
            manifest["license_status"], "not_selected_no_distribution_authorized"
        )
        self.assertEqual(
            report["model_manifest"],
            {
                "file": manifest_path.name,
                "bytes": len(manifest_raw),
                "sha256": hashlib.sha256(manifest_raw).hexdigest(),
            },
        )
        quality = report["quality_dev_only"]
        self.assertEqual(quality["fp32"]["top1_correct"], 1_640)
        self.assertEqual(quality["fp32"]["harm_count"], 23)
        self.assertEqual(quality["int8"]["top1_correct"], 1_636)
        self.assertAlmostEqual(quality["relative_error_reduction"], 0.2673267327)
        self.assertAlmostEqual(quality["baseline_correct_harm_rate"], 0.0145018916)
        self.assertAlmostEqual(quality["int8_top1_loss_percentage_points"], 0.22371365)
        cpu = report["windows_cpu_batch_one"]
        self.assertEqual(cpu["contract"]["measured_runs"], 10_000)
        self.assertEqual(cpu["contract"]["failure_count"], 0)
        self.assertTrue(cpu["contract"]["gpu_disabled"])
        self.assertEqual(cpu["contract"]["provider"], ["CPUExecutionProvider"])
        self.assertFalse(report["gates"]["gate_a_pass"])
        self.assertFalse(report["gates"]["gate_b_pass"])
        self.assertFalse(report["gates"]["gate_c_pass"])
        self.assertFalse(report["final_holdout_used"])
        self.assertFalse(report["production_change_authorized"])
        self.assertFalse(report["artifact_distribution_authorized"])
        self.assertFalse(
            report["gates"]["checks"]["production_worker_roundtrip_measured"]
        )
        self.assertFalse(report["gates"]["checks"]["production_peak_memory_measured"])
        forbidden = {
            "query",
            "document",
            "text",
            "surface",
            "reading",
            "left_context",
            "stable_id",
            "rows",
            "notes",
        }
        self.assertTrue(forbidden.isdisjoint(object_keys(manifest)))
        self.assertTrue(forbidden.isdisjoint(object_keys(report)))

    def test_issue21_retraining_decision_follows_the_preregistered_rules(self) -> None:
        raw = (REPORTS / "issue-21-retrain-experiment.json").read_bytes()
        report = json.loads(raw)
        self.assertEqual(
            raw,
            (
                json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                + "\n"
            ).encode("utf-8"),
        )
        self.assertEqual(report["report_kind"], "sakura_rerank_issue21_retraining_experiment")
        self.assertEqual(report["status"], "research_only_gate_a_failed")
        self.assertFalse(report["final_holdout_used"])
        self.assertFalse(report["production_change_authorized"])
        self.assertEqual(report["protocol"]["dev_evaluations"], 1)
        self.assertTrue(report["reproduction_of_prototype_without_dev"]["all_20_train_losses_equal"])
        self.assertTrue(report["reproduction_of_prototype_without_dev"]["epoch3_weights_equal"])
        self.assertEqual(sum(report["folds"]["fold_rows"]), 12_516)
        self.assertTrue(report["v1_prototype_reference"]["epoch_selected_on_dev"])
        self.assertTrue(report["independent_recomputation"]["matches"])
        seeds = report["protocol"]["seeds"]
        alpha = report["protocol"]["alpha_bonferroni"]
        self.assertEqual(alpha, 0.025)
        per_model = report["per_model"]

        def total(recipe: str, split: str, field: str) -> int:
            return sum(per_model[f"{recipe}-s{seed}"][split][field] for seed in seeds)

        passing = []
        for candidate in ("C1", "C2"):
            summary = report["candidates"][candidate]
            tests = {
                **summary["mcnemar_oof_vs_B0_gating"],
                **summary["mcnemar_dev_vs_B0_informational"],
            }
            for test in tests.values():
                count = test["b"] + test["c"]
                tail = sum(math.comb(count, index) for index in range(min(test["b"], test["c"]) + 1))
                self.assertEqual(
                    test["p"], float(min(Fraction(1), Fraction(2 * tail, 1 << count)))
                )
            oof_passes = (
                all(
                    per_model[f"{candidate}-s{seed}"]["oof"]["correct"]
                    > per_model[f"B0-s{seed}"]["oof"]["correct"]
                    for seed in seeds
                )
                and sum(tests[f"oof-s{seed}"]["p"] < alpha for seed in seeds) >= 2
                and total(candidate, "oof", "harm") <= total("B0", "oof", "harm")
            )
            dev_passes = total(candidate, "dev", "correct") >= total(
                "B0", "dev", "correct"
            ) and total(candidate, "dev", "harm") <= total("B0", "dev", "harm")
            if oof_passes and dev_passes:
                passing.append(candidate)
        self.assertEqual(passing, report["decision"]["passing"])
        self.assertEqual(passing, ["C2"])
        self.assertEqual(report["decision"]["adopted"], "C2")
        self.assertEqual(report["selection"][f"C2-s{seeds[0]}"]["epoch"], 9)
        harness = ROOT / "research" / "issue-21-retrain"
        self.assertEqual(
            report["artifacts"]["run_py_sha256"],
            hashlib.sha256((harness / "run.py").read_bytes()).hexdigest(),
        )
        self.assertEqual(
            report["independent_recomputation"]["script_sha256"],
            hashlib.sha256((harness / "devin_recompute.py").read_bytes()).hexdigest(),
        )
        forbidden = {
            "query",
            "document",
            "text",
            "surface",
            "reading",
            "left_context",
            "stable_id",
            "rows",
            "notes",
        }
        self.assertTrue(forbidden.isdisjoint(object_keys(report)))

    def test_issue21_adopted_model_is_bound_reproduced_and_fail_closed(self) -> None:
        manifest_path = MANIFESTS / "sakura-rerank-tiny-v1-research-r2.json"
        manifest_raw = manifest_path.read_bytes()
        report_raw = (REPORTS / "sakura-rerank-tiny-v1-research-r2.json").read_bytes()
        experiment_raw = (REPORTS / "issue-21-retrain-experiment.json").read_bytes()
        manifest, report, experiment = (
            json.loads(raw) for raw in (manifest_raw, report_raw, experiment_raw)
        )
        for raw, value in ((manifest_raw, manifest), (report_raw, report)):
            self.assertEqual(
                raw,
                (
                    json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                    + "\n"
                ).encode("utf-8"),
            )
        self.assertEqual(manifest["status"], "research_only_gate_a_failed")
        self.assertEqual(manifest["model_name"], "Sakura-Rerank-Tiny-v1-research-r2")
        self.assertEqual(manifest["architecture"]["feature_dim"], 7)
        self.assertEqual(manifest["recipe"]["adopted_recipe"], "C2")
        self.assertEqual(manifest["recipe"]["epochs"], experiment["selection"]["C2-s20260814"]["epoch"])
        self.assertFalse(manifest["recipe"]["dev_used_for_selection"])
        self.assertFalse(manifest["data"]["final_holdout_used"])
        implementation = manifest["implementation"]
        for binding in (implementation, implementation["v1_dependency"]):
            self.assertEqual(
                binding["sha256"],
                hashlib.sha256((ROOT / binding["file"]).read_bytes()).hexdigest(),
            )
        self.assertEqual(
            implementation["v1_dependency"]["sha256"],
            "a7ca1007ad2981f3008fa9363723f3d5c232213208ee0a4a9f89e572af3b2035",
        )
        experiment_sha256 = hashlib.sha256(experiment_raw).hexdigest()
        self.assertEqual(
            manifest["source_reports"]["issue_21_experiment_report"]["sha256"], experiment_sha256
        )
        self.assertEqual(report["issue_21_adoption"]["experiment_report_sha256"], experiment_sha256)
        self.assertEqual(
            report["model_manifest"],
            {
                "file": manifest_path.name,
                "bytes": len(manifest_raw),
                "sha256": hashlib.sha256(manifest_raw).hexdigest(),
            },
        )
        self.assertFalse(manifest["distribution_authorized"])

        # The published model reproduces the experiment's single dev evaluation.
        quality = report["quality_dev_only"]
        fp32, int8 = quality["fp32"], quality["int8"]
        evaluated = experiment["per_model"]["C2-s20260814"]["dev"]
        self.assertEqual(
            (fp32["top1_correct"], fp32["harm_count"], fp32["rescue_count"]),
            (evaluated["correct"], evaluated["harm"], evaluated["rescue"]),
        )
        self.assertEqual(fp32["record_count"], 1_788)
        baseline_errors = fp32["record_count"] - fp32["baseline_top1_correct"]
        reduction = (baseline_errors - (fp32["record_count"] - fp32["top1_correct"])) / baseline_errors
        harm_rate = fp32["harm_count"] / fp32["baseline_top1_correct"]
        int8_loss = (fp32["top1_accuracy"] - int8["top1_accuracy"]) * 100
        self.assertEqual(quality["relative_error_reduction"], round(reduction, 10))
        self.assertEqual(quality["baseline_correct_harm_rate"], round(harm_rate, 10))
        self.assertEqual(quality["int8_top1_loss_percentage_points"], round(int8_loss, 10))

        exports = manifest["exports"]
        self.assertTrue(exports["fp32"]["parity"]["dev"]["top1_equal"])
        self.assertEqual(exports["fp32"]["parity"]["dev"]["record_count"], 1_788)
        cpu = report["windows_cpu_batch_one"]
        for label in ("fp32", "int8"):
            self.assertEqual(cpu[label]["model"]["sha256"], exports[label]["sha256"])
        contract = cpu["contract"]
        self.assertEqual(contract["measured_runs"], 10_000)
        self.assertEqual(contract["failure_count"], 0)
        self.assertEqual(contract["timing_scope"], "inference_session_run_only_inputs_prebuilt")
        self.assertEqual(contract["provider"], ["CPUExecutionProvider"])
        self.assertTrue(contract["gpu_disabled"])

        checks = report["gates"]["checks"]
        self.assertEqual(checks["dev_harm_rate_at_most_0_25_percent"], harm_rate <= 0.0025)
        self.assertEqual(checks["dev_relative_error_reduction_at_least_10_percent"], reduction >= 0.10)
        self.assertEqual(checks["dev_rescue_harm_ratio_at_least_3"], fp32["rescue_harm_ratio"] >= 3)
        self.assertEqual(checks["fp32_model_p95_at_most_2_ms"], cpu["fp32"]["latency_ms"]["p95"] <= 2)
        self.assertEqual(checks["fp32_model_p99_at_most_5_ms"], cpu["fp32"]["latency_ms"]["p99"] <= 5)
        self.assertEqual(
            checks["fp32_payload_at_most_8_mib"], exports["fp32"]["bytes"] <= 8 * 1024 * 1024
        )
        self.assertEqual(checks["int8_top1_loss_at_most_0_2_percentage_points"], int8_loss <= 0.2)
        self.assertFalse(checks["production_worker_roundtrip_measured"])
        self.assertFalse(checks["production_peak_memory_measured"])
        self.assertEqual(
            report["gates"]["unmet_checks"], sorted(name for name, ok in checks.items() if not ok)
        )
        for gate in ("gate_a_pass", "gate_b_pass", "gate_c_pass"):
            self.assertFalse(report["gates"][gate])
        self.assertFalse(report["final_holdout_used"])
        self.assertFalse(report["production_change_authorized"])
        self.assertFalse(report["artifact_distribution_authorized"])
        forbidden = {
            "query",
            "document",
            "text",
            "surface",
            "reading",
            "left_context",
            "stable_id",
            "rows",
            "notes",
        }
        self.assertTrue(forbidden.isdisjoint(object_keys(manifest)))
        self.assertTrue(forbidden.isdisjoint(object_keys(report)))

    def test_v1_latency_remeasurement_uses_the_r2_timing_scope(self) -> None:
        raw = (REPORTS / "issue-21-v1-latency-same-scope.json").read_bytes()
        report = json.loads(raw)
        self.assertEqual(
            raw,
            (
                json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                + "\n"
            ).encode("utf-8"),
        )
        v1_manifest_raw = (MANIFESTS / "sakura-rerank-tiny-v1-research-prototype.json").read_bytes()
        v1_report_raw = (REPORTS / "sakura-rerank-tiny-v1-research-prototype.json").read_bytes()
        v1_manifest, v1_report = json.loads(v1_manifest_raw), json.loads(v1_report_raw)
        r2_report = load_report("sakura-rerank-tiny-v1-research-r2.json")
        self.assertEqual(report["report_kind"], "sakura_rerank_tiny_v1_latency_same_scope_as_r2")
        self.assertEqual(report["status"], "research_only_gate_a_failed")
        self.assertEqual(
            report["timing_scope"], r2_report["windows_cpu_batch_one"]["contract"]["timing_scope"]
        )
        self.assertEqual(
            report["v1_model_manifest_sha256"], hashlib.sha256(v1_manifest_raw).hexdigest()
        )
        for label in ("fp32", "int8"):
            self.assertEqual(report[label]["model"]["sha256"], v1_manifest["exports"][label]["sha256"])
            self.assertEqual(report[label]["provider"], ["CPUExecutionProvider"])
            self.assertEqual(
                report["published_v1_benchmark"][f"{label}_latency_ms"],
                v1_report["windows_cpu_batch_one"][label]["latency_ms"],
            )
        self.assertEqual(
            report["published_v1_benchmark"]["report_sha256"], hashlib.sha256(v1_report_raw).hexdigest()
        )
        # Repeating v1's own loop on the same machine is what isolates the
        # timing scope, rather than the platform, as the cause of the gap.
        repeated = report["published_v1_benchmark"]["fp32_latency_ms_remeasured_with_published_method"]
        self.assertGreater(repeated["p50"], 2 * report["fp32"]["latency_ms"]["p50"])
        self.assertLessEqual(report["fp32"]["latency_ms"]["p95"], 2)
        self.assertEqual(
            report["script_sha256"],
            hashlib.sha256(
                (ROOT / "research" / "issue-21-retrain" / "v1_latency_same_scope.py").read_bytes()
            ).hexdigest(),
        )
        contract = report["contract"]
        self.assertEqual(contract["measured_runs"], 10_000)
        self.assertEqual(contract["failure_count"], 0)
        self.assertEqual(contract["batch_size"], 1)
        self.assertFalse(report["final_holdout_used"])
        self.assertFalse(report["raw_text_in_report"])
        self.assertFalse(report["raw_stable_ids_in_report"])
        forbidden = {
            "query",
            "document",
            "text",
            "surface",
            "reading",
            "left_context",
            "stable_id",
            "rows",
            "notes",
        }
        self.assertTrue(forbidden.isdisjoint(object_keys(report)))

    def test_sakura_jqara_diagnostic_is_pinned_aggregate_only_and_out_of_domain(self) -> None:
        path = REPORTS / "sakura-rerank-tiny-v1-jqara-ood.json"
        raw = path.read_bytes()
        report = json.loads(raw)
        self.assertEqual(
            raw,
            (
                json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                + "\n"
            ).encode("utf-8"),
        )
        manifest = json.loads(
            (MANIFESTS / "sakura-rerank-tiny-v1-research-prototype.json").read_bytes()
        )
        self.assertEqual(report["status"], "research_only_out_of_domain")
        self.assertEqual(report["task"]["name"], "JQaRARerankingLite")
        self.assertEqual(report["task"]["main_score"], "ndcg_at_10")
        self.assertEqual(report["task"]["score"], 0.18492)
        self.assertEqual(report["model"]["sha256"], manifest["exports"]["fp32"]["sha256"])
        self.assertEqual(report["model"]["bytes"], manifest["exports"]["fp32"]["bytes"])
        self.assertEqual(report["adapter"]["pair_count"], 98_941)
        self.assertEqual(report["adapter"]["task_metadata_pair_count"], 91_353)
        self.assertEqual(report["adapter"]["document_truncated_count"], 97_795)
        self.assertFalse(report["limitations"]["directly_comparable_to_native_cross_encoders"])
        self.assertFalse(report["limitations"]["gate_b_evidence"])
        self.assertFalse(report["limitations"]["production_change_authorized"])
        self.assertFalse(report["limitations"]["final_holdout_used"])
        forbidden = {
            "query",
            "document",
            "text",
            "surface",
            "reading",
            "left_context",
            "stable_id",
            "rows",
            "notes",
        }
        self.assertTrue(forbidden.isdisjoint(object_keys(report)))

    def test_sakura_ime_three_model_comparison_is_fair_bound_and_fail_closed(self) -> None:
        path = REPORTS / "sakura-ime-three-model-comparison.json"
        raw = path.read_bytes()
        report = json.loads(raw)
        self.assertEqual(
            raw,
            (
                json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                + "\n"
            ).encode("utf-8"),
        )
        self.assertEqual(report["status"], "research_only_dev")
        benchmark = report["benchmark"]
        self.assertEqual(benchmark["split"], "dev")
        self.assertEqual(benchmark["record_count"], 1_788)
        self.assertEqual(benchmark["candidate_limit"], 6)
        self.assertFalse(benchmark["final_holdout_used"])
        models = {model["key"]: model for model in report["models"]}
        self.assertEqual(set(models), {"sakura", "tiny", "xsmall"})
        self.assertAlmostEqual(models["sakura"]["quality"]["top1_accuracy"], 0.9172259508)
        self.assertAlmostEqual(models["tiny"]["quality"]["top1_accuracy"], 0.2058165548)
        self.assertAlmostEqual(models["xsmall"]["quality"]["top1_accuracy"], 0.2086129754)
        self.assertEqual(models["sakura"]["input_adapter"], "native_sakura_ime_features")
        self.assertEqual(models["tiny"]["input_adapter"], models["xsmall"]["input_adapter"])
        for model in models.values():
            self.assertEqual(model["quality"]["record_count"], 1_788)
            self.assertGreater(model["latency_ms_per_conversion_request"]["p50"], 0)
        self.assertEqual(report["decision"]["best_dev_top1_model"], "sakura")
        self.assertFalse(report["decision"]["gate_b_evidence"])
        self.assertFalse(report["decision"]["production_change_authorized"])
        self.assertEqual(len(report["inputs"]), 3)
        forbidden = {
            "query",
            "document",
            "text",
            "surface",
            "reading",
            "left_context",
            "stable_id",
            "rows",
            "notes",
        }
        self.assertTrue(forbidden.isdisjoint(object_keys(report)))

    def test_issue25_confidence_gate_decision_follows_the_preregistered_rules(self) -> None:
        raw = (REPORTS / "issue-25-confidence-gate.json").read_bytes()
        report = json.loads(raw)
        self.assertEqual(
            raw,
            (
                json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                + "\n"
            ).encode("utf-8"),
        )
        self.assertEqual(report["report_kind"], "sakura_rerank_issue25_confidence_gate")
        self.assertEqual(report["status"], "research_only_gate_a_failed")
        self.assertFalse(report["final_holdout_used"])
        self.assertFalse(report["production_change_authorized"])
        self.assertEqual(
            report["plan_body_sha256"],
            "461190b3be9069601f8916b703bdfc0c6d410c1d55956459be19d40312b23b99",
        )
        protocol = report["protocol"]
        self.assertTrue(protocol["decision_written_before_dev"])
        self.assertEqual(protocol["dev_evaluations"], 1)
        self.assertEqual(protocol["harm_rate_limit"], "1/400")
        self.assertEqual(protocol["one_sided_alpha"], "1/20")
        base_correct = report["train"]["baseline_correct"]
        base_errors = report["train"]["baseline_errors"]
        self.assertEqual((base_correct, base_errors), (11_120, 1_396))
        self.assertEqual(base_correct + base_errors, report["train"]["row_count"])

        k_max = binomial_harm_budget
        self.assertEqual(k_max(base_correct), 18)
        exact_rules = {"main": {"L", "P"}, "fixed_L": {"L"}, "fixed_P": {"P"}}
        per_seed_pass = {}
        for seed in map(str, protocol["seeds"]):
            rules = report["crossfit"][seed]
            self.assertEqual(set(rules), {*exact_rules, "reference_issue21"})
            for name, body in rules.items():
                folds = body["folds"]
                self.assertEqual([fold["fold"] for fold in folds], list(range(5)))
                for fold in folds:
                    inner = fold["inner_baseline_correct"]
                    expected = inner // 400 if name == "reference_issue21" else k_max(inner)
                    self.assertEqual(fold["harm_budget"], expected)
                    allowed = {"L"} if name == "reference_issue21" else exact_rules[name]
                    self.assertIn(fold["score"], allowed)
                self.assertEqual(sum(fold["inner_baseline_correct"] for fold in folds), 4 * base_correct)
                totals = body["totals"]
                for field in ("correct", "harm", "rescue", "overrides"):
                    self.assertEqual(totals[field], sum(fold["held_out"][field] for fold in folds))
                self.assertEqual(
                    totals["correct"], base_correct - totals["harm"] + totals["rescue"]
                )
                harm, rescue = totals["harm"], totals["rescue"]
                criteria = {
                    "harm_rate_at_most_0_25_percent": 400 * harm <= base_correct,
                    "rescue_at_least_3x_harm": rescue >= 3 * harm,
                    "rer_at_least_10_percent": 10 * (rescue - harm) >= base_errors,
                }
                self.assertEqual(body["derived"]["criteria"], criteria)
                if name == "main":
                    per_seed_pass[seed] = all(criteria.values())
            final = report["final_selection"][seed]["main"]
            self.assertEqual(final["harm_budget"], 18)
            self.assertLessEqual(final["gate"]["selection_outcome"]["harm"], 18)
            self.assertEqual(
                report["dev_reference"][seed]["gate"],
                {"score": final["gate"]["score"], "tau": final["gate"]["tau"]},
            )
        self.assertEqual(report["decision"]["per_seed_pass"], per_seed_pass)
        self.assertEqual(per_seed_pass, {"20260814": False, "20261103": True, "20261104": True})
        self.assertFalse(report["decision"]["adopted"])
        int8 = report["int8_reference"]
        self.assertEqual(int8["fp32_vs_stored_decision_mismatch_count"], 0)
        self.assertEqual(int8["int8_vs_fp32_decision_mismatch_count"], 0)
        self.assertEqual(int8["gate"], report["dev_reference"]["20260814"]["gate"])
        harness = ROOT / "research" / "issue-25-confidence-gate"
        self.assertEqual(
            report["artifacts"]["run_py_sha256"],
            hashlib.sha256((harness / "run.py").read_bytes()).hexdigest(),
        )
        self.assertTrue(report["independent_recomputation"]["matches"])
        self.assertEqual(
            report["independent_recomputation"]["script_sha256"],
            hashlib.sha256((harness / "recompute.py").read_bytes()).hexdigest(),
        )
        forbidden = {
            "query",
            "document",
            "text",
            "surface",
            "reading",
            "left_context",
            "stable_id",
            "rows",
            "notes",
        }
        self.assertTrue(forbidden.isdisjoint(object_keys(report)))

    def test_issue27_ensemble_gate_decision_follows_the_preregistered_rules(self) -> None:
        raw = (REPORTS / "issue-27-ensemble-gate.json").read_bytes()
        report = json.loads(raw)
        self.assertEqual(
            raw,
            (
                json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                + "\n"
            ).encode("utf-8"),
        )
        self.assertEqual(report["report_kind"], "sakura_rerank_issue27_ensemble_gate")
        self.assertEqual(report["status"], "research_only_gate_a_failed")
        for flag in (
            "final_holdout_used",
            "production_change_authorized",
            "artifact_distribution_authorized",
            "raw_text_in_report",
            "raw_stable_ids_in_report",
        ):
            self.assertIs(report[flag], False, flag)
        self.assertEqual(
            report["plan_body_sha256"],
            "531393e6c0082d1f50f24e9779b330427ff6555c9310554fed0d72c39001a8f3",
        )
        protocol = report["protocol"]
        self.assertTrue(protocol["accuracy_decision_written_before_dev"])
        self.assertEqual(protocol["dev_evaluations"], 1)
        self.assertEqual(
            (protocol["p95_limit_ms"], protocol["warmup_runs"], protocol["measured_runs"]),
            (2.0, 100, 10_000),
        )
        seeds = [str(seed) for seed in protocol["seeds"]]
        self.assertEqual(seeds, ["20260814", "20261103", "20261104"])
        base_correct = report["train"]["baseline_correct"]
        base_errors = report["train"]["baseline_errors"]
        self.assertEqual((base_correct, base_errors), (11_120, 1_396))
        self.assertEqual(base_correct + base_errors, report["train"]["row_count"])

        exact_rules = {"main": {"L", "P"}, "fixed_L": {"L"}, "fixed_P": {"P"}}
        self.assertEqual(set(report["crossfit"]), {*exact_rules, "reference_issue21"})
        for name, body in report["crossfit"].items():
            folds = body["folds"]
            self.assertEqual([fold["fold"] for fold in folds], list(range(5)))
            for fold in folds:
                inner = fold["inner_baseline_correct"]
                expected = inner // 400 if name == "reference_issue21" else binomial_harm_budget(inner)
                self.assertEqual(fold["harm_budget"], expected)
                self.assertIn(fold["score"], exact_rules.get(name, {"L"}))
                self.assertEqual(list(fold["epochs"]), seeds)
                self.assertTrue(all(1 <= epoch <= 20 for epoch in fold["epochs"].values()))
            self.assertEqual(sum(fold["inner_baseline_correct"] for fold in folds), 4 * base_correct)
            totals = body["totals"]
            for field in ("correct", "harm", "rescue", "overrides"):
                self.assertEqual(totals[field], sum(fold["held_out"][field] for fold in folds))
            self.assertEqual(totals["correct"], base_correct - totals["harm"] + totals["rescue"])
            self.assertEqual(
                body["derived"]["criteria"], criteria_1_to_3(totals, base_correct, base_errors)
            )

        final = report["final_selection"]
        self.assertEqual(final["epochs"], {"20260814": 9, "20261103": 8, "20261104": 10})
        self.assertEqual(final["main"]["harm_budget"], binomial_harm_budget(base_correct))
        self.assertLessEqual(final["main"]["gate"]["selection_outcome"]["harm"], 18)
        final_gate = {"score": final["main"]["gate"]["score"], "tau": final["main"]["gate"]["tau"]}

        export = report["export"]
        self.assertEqual(export["final_gate"], final_gate)
        parity = export["parity"]
        self.assertEqual(parity["record_count"], 1_788)
        self.assertEqual(export["criterion_5_pass"], parity["fp32_vs_stored_decision_mismatch_count"] == 0)
        self.assertEqual(
            set(export["checkpoint_sha256"].items()),
            {(seed, report["inputs"][f"final/C2-s{seed}.pt"]) for seed in seeds},
        )
        benchmarks = report["benchmarks"]
        self.assertEqual(set(benchmarks), {"fp32", "int8", "r2-single-fp32"})
        for label, bench in benchmarks.items():
            contract = bench["contract"]
            self.assertEqual(
                (
                    contract["batch_size"],
                    contract["ort_intra_op_threads"],
                    contract["ort_inter_op_threads"],
                    contract["warmup_runs"],
                    contract["measured_runs"],
                    contract["failure_count"],
                    contract["timing_scope"],
                ),
                (1, 1, 1, 100, 10_000, 0, "inference_session_run_only_inputs_prebuilt"),
                label,
            )
            self.assertFalse(contract["final_holdout_used"])
        self.assertEqual(benchmarks["fp32"]["model_sha256"], export["onnx"]["fp32"]["sha256"])
        self.assertEqual(benchmarks["int8"]["model_sha256"], export["onnx"]["int8"]["sha256"])
        self.assertEqual(benchmarks["r2-single-fp32"]["model_sha256"], report["inputs"]["r2_fp32_onnx"])

        criteria = {
            **criteria_1_to_3(report["crossfit"]["main"]["totals"], base_correct, base_errors),
            "fp32_ensemble_p95_at_most_2_ms": benchmarks["fp32"]["latency_ms"]["p95"] <= 2.0,
            "fp32_decisions_equal_stored_on_all_dev_rows": export["criterion_5_pass"],
        }
        self.assertEqual(report["decision"]["criteria"], criteria)
        self.assertEqual(report["decision"]["adopted"], all(criteria.values()))
        self.assertFalse(report["decision"]["adopted"])
        self.assertEqual(
            [name for name, passed in criteria.items() if not passed],
            ["fp32_ensemble_p95_at_most_2_ms"],
        )

        dev = report["dev_reference"]
        self.assertEqual(dev["gate"], final_gate)
        self.assertEqual(
            (dev["base_correct"] + dev["base_errors"], report["dev"]["row_count"]), (1_788, 1_788)
        )
        for outcome in (dev["gated"], dev["ungated"]):
            self.assertEqual(outcome["correct"], dev["base_correct"] - outcome["harm"] + outcome["rescue"])
        self.assertEqual(
            dev["gated_derived"]["criteria"],
            criteria_1_to_3(dev["gated"], dev["base_correct"], dev["base_errors"]),
        )

        harness = ROOT / "research" / "issue-27-ensemble-gate"
        self.assertEqual(
            report["artifacts"]["run_py_sha256"],
            hashlib.sha256((harness / "run.py").read_bytes()).hexdigest(),
        )
        self.assertEqual(
            report["inputs"]["issue25_run_py"],
            hashlib.sha256(
                (ROOT / "research" / "issue-25-confidence-gate" / "run.py").read_bytes()
            ).hexdigest(),
        )
        self.assertTrue(report["independent_recomputation"]["matches"])
        self.assertEqual(
            report["independent_recomputation"]["script_sha256"],
            hashlib.sha256((harness / "recompute.py").read_bytes()).hexdigest(),
        )
        forbidden = {
            "query",
            "document",
            "text",
            "surface",
            "reading",
            "left_context",
            "stable_id",
            "rows",
            "notes",
        }
        self.assertTrue(forbidden.isdisjoint(object_keys(report)))

    def test_issue29_distill_gate_decision_follows_the_preregistered_rules(self) -> None:
        raw = (REPORTS / "issue-29-distill-gate.json").read_bytes()
        report = json.loads(raw)
        self.assertEqual(
            raw,
            (
                json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                + "\n"
            ).encode("utf-8"),
        )
        self.assertEqual(report["report_kind"], "sakura_rerank_issue29_distill_gate")
        self.assertEqual(report["status"], "research_only_gate_a_failed")
        for flag in (
            "final_holdout_used",
            "production_change_authorized",
            "artifact_distribution_authorized",
            "raw_text_in_report",
            "raw_stable_ids_in_report",
        ):
            self.assertIs(report[flag], False, flag)
        self.assertEqual(
            report["plan_body_sha256"],
            "93f0ccc4908dbbb07b16ea91733af4393bcb0314c195249dccb3ef442ec2a22d",
        )
        protocol = report["protocol"]
        self.assertTrue(protocol["accuracy_decision_written_before_dev"])
        self.assertEqual(protocol["dev_evaluations"], 1)
        self.assertEqual((protocol["kd_weight"], protocol["temperature"]), (0.5, 2.0))
        self.assertEqual(
            (protocol["p95_limit_ms"], protocol["warmup_runs"], protocol["measured_runs"]),
            (2.0, 100, 10_000),
        )
        self.assertEqual(
            protocol["nested_teacher_pairs"],
            [[a, b] for a in range(5) for b in range(a + 1, 5)],
        )
        seeds = [str(seed) for seed in protocol["seeds"]]
        self.assertEqual(seeds, ["20260814", "20261103", "20261104"])
        self.assertEqual(protocol["artifact_seed"], 20260814)
        base_correct = report["train"]["baseline_correct"]
        base_errors = report["train"]["baseline_errors"]
        self.assertEqual((base_correct, base_errors), (11_120, 1_396))
        self.assertEqual(base_correct + base_errors, report["train"]["row_count"])

        parity = report["parity"]
        self.assertEqual((parity["seed"], parity["fold"], parity["kd_weight"]), (20260814, 0, 0.0))
        self.assertEqual([check["epoch"] for check in parity["checks"]], [1, 2])
        self.assertTrue(all(check["bitwise_equal"] for check in parity["checks"]))
        self.assertTrue(parity["identical"])

        teacher_folds = report["teachers"]["folds"]
        self.assertEqual([fold["fold"] for fold in teacher_folds], list(range(5)))
        self.assertEqual(sum(fold["row_count"] for fold in teacher_folds), 4 * report["train"]["row_count"])
        self.assertEqual(sum(fold["baseline_correct"] for fold in teacher_folds), 4 * base_correct)
        for fold in teacher_folds:
            self.assertEqual(list(fold["epochs"]), seeds)
            self.assertTrue(all(1 <= epoch <= 20 for epoch in fold["epochs"].values()))
        self.assertEqual(
            report["teachers"]["final"]["epochs"], {"20260814": 9, "20261103": 8, "20261104": 10}
        )

        exact_rules = {"main": {"L", "P"}, "fixed_L": {"L"}, "fixed_P": {"P"}}
        self.assertEqual(list(report["crossfit"]), seeds)
        per_seed = {}
        for seed, rules in report["crossfit"].items():
            self.assertEqual(set(rules), {*exact_rules, "reference_issue21"})
            for name, body in rules.items():
                folds = body["folds"]
                self.assertEqual([fold["fold"] for fold in folds], list(range(5)))
                for fold in folds:
                    inner = fold["inner_baseline_correct"]
                    expected = inner // 400 if name == "reference_issue21" else binomial_harm_budget(inner)
                    self.assertEqual(fold["harm_budget"], expected)
                    self.assertIn(fold["score"], exact_rules.get(name, {"L"}))
                    self.assertTrue(1 <= fold["epoch"] <= 20)
                self.assertEqual(sum(fold["inner_baseline_correct"] for fold in folds), 4 * base_correct)
                totals = body["totals"]
                for field in ("correct", "harm", "rescue", "overrides"):
                    self.assertEqual(totals[field], sum(fold["held_out"][field] for fold in folds))
                self.assertEqual(totals["correct"], base_correct - totals["harm"] + totals["rescue"])
                self.assertEqual(
                    body["derived"]["criteria"], criteria_1_to_3(totals, base_correct, base_errors)
                )
            per_seed[seed] = criteria_1_to_3(rules["main"]["totals"], base_correct, base_errors)
        self.assertEqual(report["decision"]["per_seed_criteria"], per_seed)

        final = report["final_selection"]
        self.assertEqual(final["seed"], 20260814)
        self.assertTrue(1 <= final["epoch"] <= 20)
        self.assertEqual(final["main"]["harm_budget"], binomial_harm_budget(base_correct))
        self.assertLessEqual(final["main"]["gate"]["selection_outcome"]["harm"], 18)
        final_gate = {"score": final["main"]["gate"]["score"], "tau": final["main"]["gate"]["tau"]}
        student = report["final_student"]
        self.assertEqual((student["seed"], student["epoch"]), (20260814, final["epoch"]))

        export = report["export"]
        self.assertEqual(export["final_gate"], final_gate)
        self.assertEqual(export["checkpoint_sha256"], student["checkpoint_sha256"])
        parity_dev = export["parity"]
        self.assertEqual(parity_dev["record_count"], 1_788)
        self.assertEqual(
            export["criterion_5_pass"], parity_dev["fp32_vs_stored_decision_mismatch_count"] == 0
        )
        benchmarks = report["benchmarks"]
        self.assertEqual(set(benchmarks), {"fp32", "int8", "r2-single-fp32"})
        for label, bench in benchmarks.items():
            contract = bench["contract"]
            self.assertEqual(
                (
                    contract["batch_size"],
                    contract["ort_intra_op_threads"],
                    contract["ort_inter_op_threads"],
                    contract["warmup_runs"],
                    contract["measured_runs"],
                    contract["failure_count"],
                    contract["timing_scope"],
                ),
                (1, 1, 1, 100, 10_000, 0, "inference_session_run_only_inputs_prebuilt"),
                label,
            )
            self.assertFalse(contract["final_holdout_used"])
        self.assertEqual(benchmarks["fp32"]["model_sha256"], export["onnx"]["fp32"]["sha256"])
        self.assertEqual(benchmarks["int8"]["model_sha256"], export["onnx"]["int8"]["sha256"])
        self.assertEqual(
            benchmarks["r2-single-fp32"]["model_sha256"],
            report["inputs"]["sakura-rerank-tiny-v1-research-r2-fp32.onnx"],
        )

        criteria = {
            name: all(per_seed[seed][name] for seed in seeds)
            for name in ("harm_rate_at_most_0_25_percent", "rescue_at_least_3x_harm", "rer_at_least_10_percent")
        }
        criteria["fp32_student_p95_at_most_2_ms"] = benchmarks["fp32"]["latency_ms"]["p95"] <= 2.0
        criteria["fp32_decisions_equal_stored_on_all_dev_rows"] = export["criterion_5_pass"]
        self.assertEqual(report["decision"]["criteria"], criteria)
        self.assertEqual(report["decision"]["adopted"], all(criteria.values()))
        self.assertTrue(report["decision"]["adopted"])

        dev = report["dev_reference"]
        self.assertEqual(dev["gate"], final_gate)
        self.assertEqual(
            (dev["base_correct"] + dev["base_errors"], report["dev"]["row_count"]), (1_788, 1_788)
        )
        for outcome in (dev["gated"], dev["ungated"]):
            self.assertEqual(outcome["correct"], dev["base_correct"] - outcome["harm"] + outcome["rescue"])
        self.assertEqual(
            dev["gated_derived"]["criteria"],
            criteria_1_to_3(dev["gated"], dev["base_correct"], dev["base_errors"]),
        )

        harness = ROOT / "research" / "issue-29-distill-gate"
        self.assertEqual(
            report["artifacts"]["run_py_sha256"],
            hashlib.sha256((harness / "run.py").read_bytes()).hexdigest(),
        )
        for key, path in (
            ("issue21_run_py", ROOT / "research" / "issue-21-retrain" / "run.py"),
            ("issue25_run_py", ROOT / "research" / "issue-25-confidence-gate" / "run.py"),
        ):
            self.assertEqual(report["inputs"][key], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertTrue(report["independent_recomputation"]["matches"])
        self.assertEqual(
            report["independent_recomputation"]["script_sha256"],
            hashlib.sha256((harness / "recompute.py").read_bytes()).hexdigest(),
        )
        forbidden = {
            "query",
            "document",
            "text",
            "surface",
            "reading",
            "left_context",
            "stable_id",
            "rows",
            "notes",
        }
        self.assertTrue(forbidden.isdisjoint(object_keys(report)))


if __name__ == "__main__":
    unittest.main()
