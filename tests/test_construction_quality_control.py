from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from construction.common.pipeline_common import RuntimeConfig  # noqa: E402
from construction.quality_control import review as core  # noqa: E402


def _manifest_record(
    record_id: str,
    *,
    edit_type: str = "attribute",
    edited_image_path: str = "/tmp/edited.png",
) -> dict[str, object]:
    return {
        "record_id": record_id,
        "concept_id": "00001",
        "raw_concept": "cup",
        "edit_type": edit_type,
        "target_key": "attribute_type=color|target_attribute=blue",
        "source_image_path": "/tmp/source.jpg",
        "edited_image_path": edited_image_path,
        "edit_prompt": "Change the cup color to blue.",
    }


class EditQualityPromptTests(unittest.TestCase):
    def test_prompt_states_single_image_boundary_and_json_schema(self) -> None:
        prompt = core.build_quality_prompt(_manifest_record("r1"))

        self.assertIn("You see only the edited image", prompt)
        self.assertIn("Change the cup color to blue.", prompt)
        self.assertIn('"edit_fulfillment"', prompt)
        self.assertIn('"uncertain"', prompt)
        self.assertIn("Return exactly one JSON object", prompt)

    def test_chinese_review_instruction_for_attribute_keeps_target_terms(self) -> None:
        instruction = core.build_chinese_review_instruction(_manifest_record("r1"))

        self.assertIn("请检查编辑图", instruction)
        self.assertIn("cup", instruction)
        self.assertIn("颜色", instruction)
        self.assertIn("blue", instruction)
        self.assertNotIn("Change the cup color to blue.", instruction)

    def test_chinese_review_instruction_for_replacement(self) -> None:
        record = {
            **_manifest_record("r2", edit_type="replacement"),
            "raw_concept": "aircraft_carrier",
            "target_key": "distance_level=far|target_concept=cruise ship",
        }

        instruction = core.build_chinese_review_instruction(record)

        self.assertIn("替换为", instruction)
        self.assertIn("aircraft carrier", instruction)
        self.assertIn("cruise ship", instruction)


class EditQualityValidationTests(unittest.TestCase):
    def test_validate_normalizes_statuses_and_derives_overall_fail(self) -> None:
        parsed = {
            "edit_fulfillment": "PASS",
            "visual_quality": "fail",
            "semantic_consistency": "pass",
            "overall_decision": "pass",
            "failure_labels": [],
            "rationale": "There is visible distortion.",
        }

        result = core.validate_quality_record(parsed, _manifest_record("r1"))

        self.assertEqual(result["record_id"], "r1")
        self.assertEqual(result["edit_fulfillment"], "pass")
        self.assertEqual(result["visual_quality"], "fail")
        self.assertEqual(result["overall_decision"], "fail")
        self.assertEqual(result["failure_labels"], ["visual_artifact"])

    def test_validate_marks_uncertain_with_default_comparison_needed_label(
        self,
    ) -> None:
        parsed = {
            "edit_fulfillment": "uncertain",
            "visual_quality": "pass",
            "semantic_consistency": "pass",
            "overall_decision": "pass",
            "failure_labels": [],
            "rationale": "The original image is needed.",
        }

        result = core.validate_quality_record(parsed, _manifest_record("r1"))

        self.assertEqual(result["overall_decision"], "uncertain")
        self.assertEqual(result["failure_labels"], ["comparison_needed"])

    def test_validate_rejects_unknown_failure_label(self) -> None:
        parsed = {
            "edit_fulfillment": "pass",
            "visual_quality": "pass",
            "semantic_consistency": "pass",
            "overall_decision": "pass",
            "failure_labels": ["bad_magic"],
            "rationale": "Looks fine.",
        }

        with self.assertRaises(core.EditQualityCheckValidationError):
            core.validate_quality_record(parsed, _manifest_record("r1"))


class EditQualityResumeTests(unittest.TestCase):
    def test_prepare_quality_jobs_skips_existing_record_ids_not_entire_concepts(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            canonical = tmp_dir / core.CANONICAL_FILENAME
            canonical.write_text(
                json.dumps(
                    {
                        **_manifest_record("r1"),
                        "edit_fulfillment": "pass",
                        "visual_quality": "pass",
                        "semantic_consistency": "pass",
                        "overall_decision": "pass",
                        "failure_labels": [],
                        "rationale": "ok",
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            pending, skipped = core.prepare_quality_jobs(
                [_manifest_record("r1"), _manifest_record("r2")],
                canonical,
                force=False,
                limit=None,
            )

        self.assertEqual(skipped, 1)
        self.assertEqual([record["record_id"] for record in pending], ["r2"])


class EditQualityBatchTests(unittest.TestCase):
    def test_missing_edited_image_becomes_deterministic_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            output_dir = tmp_dir / "out"
            record = _manifest_record(
                "r1", edited_image_path=str(tmp_dir / "missing.png")
            )

            def infer_one(_record):
                raise AssertionError("model should not be called for missing image")

            summary = core.run_edit_quality_check_batch(
                [record],
                infer_one=infer_one,
                output_dir=output_dir,
                runtime=RuntimeConfig(
                    backend="test", model="fake", gpus=[], max_new_tokens=1
                ),
                retries=0,
            )
            results = core.read_jsonl(output_dir / core.CANONICAL_FILENAME)

        self.assertEqual(summary.succeeded, 1)
        self.assertEqual(results[0]["overall_decision"], "fail")
        self.assertEqual(results[0]["failure_labels"], ["missing_image"])


class HumanReviewSamplingTests(unittest.TestCase):
    def _vlm_record(
        self, record_id: str, decision: str, edit_type: str
    ) -> dict[str, object]:
        labels = [] if decision == "pass" else ["edit_error"]
        return {
            **_manifest_record(record_id, edit_type=edit_type),
            "edit_fulfillment": "pass" if decision == "pass" else decision,
            "visual_quality": "pass",
            "semantic_consistency": "pass",
            "overall_decision": decision,
            "failure_labels": labels,
            "rationale": "rationale",
        }

    def test_review_records_include_all_fail_uncertain_and_sample_pass_per_type(
        self,
    ) -> None:
        records = [
            self._vlm_record("fail1", "fail", "attribute"),
            self._vlm_record("unc1", "uncertain", "background"),
        ]
        for index in range(10):
            records.append(self._vlm_record(f"pass_a_{index}", "pass", "attribute"))
            records.append(self._vlm_record(f"pass_b_{index}", "pass", "replacement"))

        review = core.build_human_review_records(records, pass_sample_rate=0.1, seed=7)
        reasons = [record["sample_reason"] for record in review]

        self.assertEqual(reasons.count("vlm_fail"), 1)
        self.assertEqual(reasons.count("vlm_uncertain"), 1)
        self.assertEqual(reasons.count("vlm_pass_random_sample"), 2)

    def test_write_review_artifacts_creates_csv_and_html(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            records = [
                self._vlm_record("fail1", "fail", "attribute"),
                self._vlm_record("pass1", "pass", "attribute"),
            ]

            review = core.write_review_artifacts(
                records,
                tmp_dir,
                pass_sample_rate=1.0,
                seed=1,
            )

            with (tmp_dir / core.HUMAN_REVIEW_MANIFEST_FILENAME).open(
                newline="", encoding="utf-8"
            ) as handle:
                rows = list(csv.DictReader(handle))
            html_path = (
                tmp_dir / core.HUMAN_REVIEW_DIRNAME / core.HUMAN_REVIEW_INDEX_FILENAME
            )
            html_text = html_path.read_text(encoding="utf-8")

        self.assertEqual(len(review), 2)
        self.assertEqual(len(rows), 2)
        self.assertIn('data-decision="pass"', html_text)
        self.assertIn('data-decision="fail"', html_text)
        self.assertNotIn('data-decision="uncertain"', html_text)
        self.assertIn("localStorage", html_text)
        self.assertIn("exportCsv", html_text)
        self.assertIn("human_decision", html_text)
        self.assertIn("human_notes", html_text)
        self.assertIn("review_instruction_zh", html_text)
        self.assertIn("请检查编辑图", html_text)
        self.assertIn("original_edit_prompt", html_text)
        self.assertIn("Change the cup color to blue.", html_text)
        self.assertIn("<details>", html_text)
        self.assertIn("通过", html_text)
        self.assertIn("不通过", html_text)


if __name__ == "__main__":
    unittest.main()
