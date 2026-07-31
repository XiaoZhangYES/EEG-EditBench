from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from construction.targets import removal as core  # noqa: E402


SOURCE_TOP_HAT = {
    "source_image_id": "00187__top_hat_01s__aaaa1111",
    "concept_id": "00187",
    "raw_concept": "top_hat",
    "main_object_description": "A black top hat placed on a red velvet chair.",
    "semantic_description": "The object is a formal headwear item, typically associated with elegance.",
    "attribute_description": "The hat is black, cylindrical, and has a shiny, smooth texture.",
    "spatial_description": (
        "The hat is centrally positioned on the chair, with the cane resting across the armrest "
        "and the gloves draped over the chair's back."
    ),
    "background_description": "The scene features a richly textured red velvet chair in a vintage setting.",
    "editability": {
        "semantic_replacement": {"status": "accept", "reason": None},
        "attribute_edit": {"status": "accept", "reason": None},
        "background_edit": {"status": "accept", "reason": None},
        "removal_edit": {"status": "accept", "reason": None},
    },
}


VALID_MODEL_REMOVAL_RECORD = {
    "removal_edits": [
        {
            "removal_target": "the complete black top hat itself",
            "fill_strategy": (
                "reconstruct the visible red velvet chair area behind the hat while preserving "
                "the cane and gloves as companion props"
            ),
            "rationale": (
                "The top hat is a clear removable main subject, and the surrounding chair fabric "
                "provides context for natural inpainting."
            ),
        }
    ],
    "insufficient": {"reason": None},
}


VALID_CANONICAL_REMOVAL_RECORD = {
    "source_image_id": "00187__top_hat_01s__aaaa1111",
    "concept_id": "00187",
    "raw_concept": "top_hat",
    **VALID_MODEL_REMOVAL_RECORD,
}


def clone_valid_removal_record() -> dict:
    return json.loads(json.dumps(VALID_MODEL_REMOVAL_RECORD))


def source_with_removal_edit(status: str, reason: str | None) -> dict:
    source = json.loads(json.dumps(SOURCE_TOP_HAT))
    source["editability"]["removal_edit"] = {"status": status, "reason": reason}
    return source


class RemovalGenerationPromptTests(unittest.TestCase):
    def test_prompt_defines_main_subject_removal_and_companion_preservation(
        self,
    ) -> None:
        prompt = core.build_removal_generation_prompt(SOURCE_TOP_HAT)

        self.assertIn(
            "main visual subject to remove: A black top hat placed on a red velvet chair.",
            prompt,
        )
        self.assertIn("raw_concept is weak metadata, not the removal boundary", prompt)
        self.assertIn("Remove the complete main visual subject itself", prompt)
        self.assertIn(
            "Preserve companion props, supporting surfaces, background objects, and scene context",
            prompt,
        )
        self.assertIn("removal_editability:", prompt)
        self.assertIn("status: accept", prompt)
        self.assertIn("cane resting across the armrest", prompt)
        self.assertIn('"removal_target"', prompt)
        self.assertIn('"fill_strategy"', prompt)
        self.assertNotIn("allowed_replacement_concepts", prompt)

    def test_prompt_includes_validation_feedback_for_retry(self) -> None:
        prompt = core.build_removal_generation_prompt(
            SOURCE_TOP_HAT,
            validation_errors=["removal_edits must contain at most one item"],
            previous_response='{"removal_edits":[],"insufficient":{"reason":null}}',
        )

        self.assertIn("Previous response validation errors:", prompt)
        self.assertIn("removal_edits must contain at most one item", prompt)
        self.assertIn('"removal_edits":[]', prompt)
        self.assertIn("Correct the schema and constraints", prompt)


class RemovalGenerationParseAndValidationTests(unittest.TestCase):
    def test_parse_model_json_accepts_plain_and_fenced_json(self) -> None:
        self.assertEqual(
            core.parse_model_json(json.dumps(VALID_MODEL_REMOVAL_RECORD)),
            VALID_MODEL_REMOVAL_RECORD,
        )
        fenced = "```json\n" + json.dumps(VALID_MODEL_REMOVAL_RECORD) + "\n```"
        self.assertEqual(core.parse_model_json(fenced), VALID_MODEL_REMOVAL_RECORD)

    def test_validate_removal_record_accepts_valid_record(self) -> None:
        validated = core.validate_removal_record(
            VALID_MODEL_REMOVAL_RECORD, SOURCE_TOP_HAT
        )

        self.assertEqual(validated, VALID_CANONICAL_REMOVAL_RECORD)

    def test_validate_removal_record_preserves_source_image_id_when_present(
        self,
    ) -> None:
        validated = core.validate_removal_record(
            VALID_MODEL_REMOVAL_RECORD,
            dict(
                SOURCE_TOP_HAT,
                source_image_id="00187__top_hat_02s__bbbb2222",
                image_path="/tmp/things/top_hat_02s.jpg",
            ),
        )

        self.assertEqual(validated["source_image_id"], "00187__top_hat_02s__bbbb2222")
        self.assertEqual(validated["image_path"], "/tmp/things/top_hat_02s.jpg")

    def test_validate_removal_record_rejects_wrong_top_level_keys(self) -> None:
        record = clone_valid_removal_record()
        record["extra"] = []

        with self.assertRaisesRegex(
            core.RemovalGenerationValidationError, "schema keys"
        ):
            core.validate_removal_record(record, SOURCE_TOP_HAT)

    def test_validate_removal_record_requires_at_most_one_edit(self) -> None:
        record = clone_valid_removal_record()
        record["removal_edits"].append(
            {
                "removal_target": "the cane",
                "fill_strategy": "reconstruct the chair armrest",
                "rationale": "A second target is not allowed.",
            }
        )

        with self.assertRaisesRegex(
            core.RemovalGenerationValidationError, "at most one"
        ):
            core.validate_removal_record(record, SOURCE_TOP_HAT)

    def test_validate_removal_record_accept_status_requires_exactly_one_edit(
        self,
    ) -> None:
        record = {
            "removal_edits": [],
            "insufficient": {"reason": "The main subject is not separable."},
        }

        with self.assertRaisesRegex(
            core.RemovalGenerationValidationError, "exactly one"
        ):
            core.validate_removal_record(record, SOURCE_TOP_HAT)

    def test_validate_removal_record_borderline_allows_empty_with_reason(self) -> None:
        record = {
            "removal_edits": [],
            "insufficient": {"reason": "The main subject is not separable."},
        }
        source = source_with_removal_edit(
            "borderline", "The subject boundary is partly ambiguous."
        )

        validated = core.validate_removal_record(record, source)

        self.assertEqual(validated["removal_edits"], [])
        self.assertEqual(
            validated["insufficient"]["reason"], "The main subject is not separable."
        )

    def test_validate_removal_record_borderline_allows_one_edit(self) -> None:
        source = source_with_removal_edit(
            "borderline", "The subject boundary is partly ambiguous."
        )

        validated = core.validate_removal_record(VALID_MODEL_REMOVAL_RECORD, source)

        self.assertEqual(
            validated["removal_edits"], VALID_MODEL_REMOVAL_RECORD["removal_edits"]
        )
        self.assertEqual(validated["insufficient"], {"reason": None})

    def test_validate_removal_record_rejects_empty_without_reason(self) -> None:
        record = {"removal_edits": [], "insufficient": {"reason": None}}
        source = source_with_removal_edit(
            "borderline", "The subject boundary is partly ambiguous."
        )

        with self.assertRaisesRegex(core.RemovalGenerationValidationError, "non-empty"):
            core.validate_removal_record(record, source)

    def test_validate_removal_record_reject_status_requires_empty_edits(self) -> None:
        source = source_with_removal_edit(
            "reject", "The subject is inseparable from the scene."
        )

        with self.assertRaisesRegex(
            core.RemovalGenerationValidationError, "empty removal_edits"
        ):
            core.validate_removal_record(VALID_MODEL_REMOVAL_RECORD, source)

    def test_read_source_records_requires_removal_edit_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            source_path = Path(tmp_dir_str) / "source.jsonl"
            source = json.loads(json.dumps(SOURCE_TOP_HAT))
            del source["editability"]["removal_edit"]
            source_path.write_text(json.dumps(source) + "\n", encoding="utf-8")

            with self.assertRaisesRegex(core.RemovalGenerationError, "removal_edit"):
                core.read_source_records(source_path)


class RemovalGenerationBatchTests(unittest.TestCase):
    def test_prepare_run_records_skips_existing_successes_and_applies_limit(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            output_dir = Path(tmp_dir_str)
            canonical = output_dir / core.CANONICAL_FILENAME
            core.append_jsonl(canonical, VALID_CANONICAL_REMOVAL_RECORD)
            records = [
                SOURCE_TOP_HAT,
                dict(
                    SOURCE_TOP_HAT,
                    source_image_id="00188__treadmill_01s__bbbb2222",
                    concept_id="00188",
                    raw_concept="treadmill",
                ),
                dict(
                    SOURCE_TOP_HAT,
                    source_image_id="00189__tube_top_01s__cccc3333",
                    concept_id="00189",
                    raw_concept="tube_top",
                ),
            ]

            pending, skipped = core.prepare_run_records(
                records, canonical, force=False, limit=1
            )

        self.assertEqual(skipped, 1)
        self.assertEqual([record["concept_id"] for record in pending], ["00188"])

    def test_prepare_run_records_uses_source_image_id_for_same_concept_train_images(
        self,
    ) -> None:
        record_a = dict(SOURCE_TOP_HAT, source_image_id="00187__top_hat_01s__aaaa1111")
        record_b = dict(
            SOURCE_TOP_HAT,
            source_image_id="00187__top_hat_02s__bbbb2222",
            main_object_description="A black top hat on a wooden shelf.",
        )
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            canonical = Path(tmp_dir_str) / core.CANONICAL_FILENAME
            core.append_jsonl(
                canonical,
                dict(
                    VALID_CANONICAL_REMOVAL_RECORD,
                    source_image_id=record_a["source_image_id"],
                ),
            )

            pending, skipped = core.prepare_run_records(
                [record_a, record_b], canonical, force=False, limit=None
            )

        self.assertEqual(skipped, 1)
        self.assertEqual(
            [record["source_image_id"] for record in pending],
            ["00187__top_hat_02s__bbbb2222"],
        )

    def test_run_removal_generation_batch_writes_canonical_and_raw_success(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            output_dir = Path(tmp_dir_str)

            def infer_one(source_record, validation_errors, previous_response):
                self.assertEqual(source_record["concept_id"], "00187")
                self.assertEqual(validation_errors, [])
                self.assertIsNone(previous_response)
                return json.dumps(VALID_MODEL_REMOVAL_RECORD)

            summary = core.run_removal_generation_batch(
                [SOURCE_TOP_HAT],
                infer_one=infer_one,
                output_dir=output_dir,
                runtime=core.RuntimeConfig("internvl-local-chat", "model", [0], 1024),
                retries=0,
                overwrite_output=False,
            )

            canonical_records = core.read_jsonl(output_dir / core.CANONICAL_FILENAME)
            raw_records = core.read_jsonl(output_dir / core.RAW_FILENAME)

        self.assertEqual(summary.succeeded, 1)
        self.assertEqual(canonical_records, [VALID_CANONICAL_REMOVAL_RECORD])
        self.assertEqual(raw_records[0]["status"], "success")
        self.assertEqual(
            raw_records[0]["parsed_record"], VALID_CANONICAL_REMOVAL_RECORD
        )

    def test_run_removal_generation_batch_writes_image_path_to_raw_audit_when_present(
        self,
    ) -> None:
        source_record = dict(SOURCE_TOP_HAT, image_path="/tmp/things/top_hat_01s.jpg")
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            output_dir = Path(tmp_dir_str)

            summary = core.run_removal_generation_batch(
                [source_record],
                infer_one=lambda source_record, validation_errors, previous_response: (
                    json.dumps(VALID_MODEL_REMOVAL_RECORD)
                ),
                output_dir=output_dir,
                runtime=core.RuntimeConfig("internvl-local-chat", "model", [0], 1024),
                retries=0,
                overwrite_output=False,
            )

            canonical_records = core.read_jsonl(output_dir / core.CANONICAL_FILENAME)
            raw_records = core.read_jsonl(output_dir / core.RAW_FILENAME)

        self.assertEqual(summary.succeeded, 1)
        self.assertEqual(
            canonical_records[0]["image_path"], "/tmp/things/top_hat_01s.jpg"
        )
        self.assertEqual(raw_records[0]["image_path"], "/tmp/things/top_hat_01s.jpg")

    def test_run_removal_generation_batch_writes_deterministic_reject_without_inference(
        self,
    ) -> None:
        source_record = source_with_removal_edit(
            "reject", "The subject is not separable from the scene."
        )
        calls = []
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            output_dir = Path(tmp_dir_str)

            summary = core.run_removal_generation_batch(
                [source_record],
                infer_one=lambda source_record, validation_errors, previous_response: (
                    calls.append(source_record) or "{}"
                ),
                output_dir=output_dir,
                runtime=core.RuntimeConfig("internvl-local-chat", "model", [0], 1024),
                retries=2,
                overwrite_output=False,
            )

            canonical_records = core.read_jsonl(output_dir / core.CANONICAL_FILENAME)
            raw_records = core.read_jsonl(output_dir / core.RAW_FILENAME)

        self.assertEqual(calls, [])
        self.assertEqual(summary.succeeded, 1)
        self.assertEqual(canonical_records[0]["removal_edits"], [])
        self.assertEqual(
            canonical_records[0]["insufficient"],
            {"reason": "The subject is not separable from the scene."},
        )
        self.assertEqual(raw_records[0]["generation_mode"], "deterministic_reject")
        self.assertEqual(raw_records[0]["attempt_count"], 0)


if __name__ == "__main__":
    unittest.main()
