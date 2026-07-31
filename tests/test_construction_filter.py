from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from construction.quality_control import filter as splits  # noqa: E402


def _vlm_row(
    record_id: str, decision: str, *, concept_id: str = "00001"
) -> dict[str, str]:
    return {
        "record_id": record_id,
        "concept_id": concept_id,
        "raw_concept": "cup",
        "edit_type": "attribute",
        "target_key": "attribute_type=color|target_attribute=blue",
        "source_image_path": f"/dataset/{concept_id}_cup/cup.jpg",
        "edited_image_path": f"/tmp/raw/{concept_id}_cup/attribute/{record_id}.png",
        "edit_prompt": "Change the cup color to blue.",
        "edit_fulfillment": decision,
        "visual_quality": "pass",
        "semantic_consistency": "pass",
        "overall_decision": decision,
        "failure_labels": "" if decision == "pass" else "comparison_needed",
        "rationale": "ok",
    }


def _human_row(record_id: str, decision: str) -> dict[str, str]:
    return {
        "review_id": f"review_{record_id}",
        "sample_reason": "vlm_uncertain",
        "record_id": record_id,
        "human_decision": decision,
        "human_notes": "",
    }


class FilteredDatasetSplitRuleTests(unittest.TestCase):
    def test_human_only_excludes_only_human_fail(self) -> None:
        fail = _human_row("r1", "fail")
        no_review = _vlm_row("r2", "fail")

        self.assertFalse(
            splits.decide_split(
                _vlm_row("r1", "pass"), fail, splits.HUMAN_ONLY_SPLIT
            ).include
        )
        decision = splits.decide_split(no_review, None, splits.HUMAN_ONLY_SPLIT)
        self.assertTrue(decision.include)
        self.assertEqual(decision.reason, "not_human_failed")

    def test_human_or_vlm_pass_uses_human_override_else_vlm_pass(self) -> None:
        self.assertTrue(
            splits.decide_split(
                _vlm_row("r1", "fail"),
                _human_row("r1", "pass"),
                splits.HUMAN_OR_VLM_PASS_SPLIT,
            ).include
        )
        self.assertFalse(
            splits.decide_split(
                _vlm_row("r2", "pass"),
                _human_row("r2", "fail"),
                splits.HUMAN_OR_VLM_PASS_SPLIT,
            ).include
        )
        self.assertTrue(
            splits.decide_split(
                _vlm_row("r3", "pass"),
                None,
                splits.HUMAN_OR_VLM_PASS_SPLIT,
            ).include
        )
        self.assertFalse(
            splits.decide_split(
                _vlm_row("r4", "uncertain"),
                None,
                splits.HUMAN_OR_VLM_PASS_SPLIT,
            ).include
        )


class FilteredDatasetBuildTests(unittest.TestCase):
    def test_build_split_copies_only_included_edits_and_writes_manifests(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            raw_dir = tmp_dir / "raw"
            quality_dir = tmp_dir / "quality"
            output_root = tmp_dir / "out"
            concept_dir = raw_dir / "00001_cup"
            edit_dir = concept_dir / "attribute"
            edit_dir.mkdir(parents=True)
            source = concept_dir / "cup.jpg"
            included_edit = edit_dir / "r1.png"
            excluded_edit = edit_dir / "r2.png"
            source.write_bytes(b"source")
            included_edit.write_bytes(b"included")
            excluded_edit.write_bytes(b"excluded")

            vlm_rows = [
                {**_vlm_row("r1", "pass"), "edited_image_path": str(included_edit)},
                {**_vlm_row("r2", "pass"), "edited_image_path": str(excluded_edit)},
            ]
            human_rows = [_human_row("r2", "fail")]
            human_by_id = {"r2": human_rows[0]}

            result = splits.build_filtered_split(
                split_name=splits.HUMAN_ONLY_SPLIT,
                raw_dataset_dir=raw_dir,
                quality_dir=quality_dir,
                output_root=output_root,
                vlm_rows=vlm_rows,
                human_rows=human_rows,
                human_by_id=human_by_id,
                human_failure_ids={"r2"},
                current_v1_splits_equivalent=True,
            )

            split_dir = output_root / splits.HUMAN_ONLY_SPLIT
            self.assertEqual(result.included_count, 1)
            self.assertTrue((split_dir / "00001_cup" / "cup.jpg").is_file())
            self.assertTrue(
                (split_dir / "00001_cup" / "attribute" / "r1.png").is_file()
            )
            self.assertFalse(
                (split_dir / "00001_cup" / "attribute" / "r2.png").exists()
            )
            self.assertTrue((split_dir / splits.INCLUDED_RECORDS_FILENAME).is_file())
            self.assertTrue((split_dir / splits.EXCLUDED_RECORDS_FILENAME).is_file())
            self.assertTrue((split_dir / splits.SUMMARY_FILENAME).is_file())


if __name__ == "__main__":
    unittest.main()
