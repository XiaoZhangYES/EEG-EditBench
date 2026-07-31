from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from construction.targets import attribute as core  # noqa: E402


SOURCE_BATON = {
    "concept_id": "00010",
    "raw_concept": "baton4",
    "main_object_description": "A hand holding a yellow baton.",
    "semantic_description": "A baton, typically used in marching bands or as a conductor's tool.",
    "attribute_description": "The baton is yellow and cylindrical, with a smooth surface.",
    "spatial_description": "The baton is held horizontally in the foreground, with a hand gripping it.",
    "background_description": "The background is blurred, with indistinct figures and a dimly lit environment.",
    "editability": {
        "semantic_replacement": {"status": "accept", "reason": None},
        "attribute_edit": {"status": "accept", "reason": None},
        "background_edit": {"status": "accept", "reason": None},
        "removal_edit": {
            "status": "borderline",
            "reason": "Removing the subject may affect the hand's grip.",
        },
    },
}


VALID_MODEL_ATTRIBUTE_RECORD = {
    "color": [
        {
            "target_attribute": "red",
            "rationale": "The baton is visibly yellow, so red creates a clear color change while preserving object identity.",
        }
    ],
    "material_or_finish": [
        {
            "target_attribute": "metallic silver",
            "rationale": "A metallic finish changes the surface appearance while keeping the baton slender and hand-held.",
        }
    ],
    "texture_or_pattern": [
        {
            "target_attribute": "black-and-white striped",
            "rationale": "Stripes alter the surface pattern without changing the baton category or spatial role.",
        }
    ],
    "shape_or_size": [
        {
            "target_attribute": "noticeably thicker",
            "rationale": "A clear thickness change affects shape cues while keeping the object recognizable as a baton.",
        }
    ],
    "state_or_condition": [],
    "insufficient_attributes": [
        {
            "attribute_type": "state_or_condition",
            "reason": "The baton has no obvious editable state that preserves object identity.",
        }
    ],
}

VALID_CANONICAL_ATTRIBUTE_RECORD = {
    "concept_id": "00010",
    "raw_concept": "baton4",
    **VALID_MODEL_ATTRIBUTE_RECORD,
}


def clone_valid_attribute_record() -> dict:
    return json.loads(json.dumps(VALID_MODEL_ATTRIBUTE_RECORD))


class AttributePromptTests(unittest.TestCase):
    def test_prompt_contains_image_specific_attribute_task_and_shape_constraints(
        self,
    ) -> None:
        prompt = core.build_attribute_generation_prompt(SOURCE_BATON)

        self.assertIn("A hand holding a yellow baton.", prompt)
        self.assertIn("The baton is yellow and cylindrical", prompt)
        self.assertIn("attribute_editability:", prompt)
        self.assertIn("status: accept", prompt)
        self.assertIn("reason: null", prompt)
        self.assertIn('"target_attribute"', prompt)
        self.assertIn('"shape_or_size"', prompt)
        self.assertIn(
            "propose clearly visible geometry changes that are obvious at a glance",
            prompt,
        )
        self.assertIn("Do not propose edits that cut, slice, break, fold", prompt)
        self.assertIn("Each target_attribute must be a short attribute phrase", prompt)
        self.assertNotIn("allowed_replacement_concepts", prompt)
        self.assertNotIn("semantic_replacement_editability", prompt)

    def test_prompt_includes_validation_feedback_for_retry(self) -> None:
        prompt = core.build_attribute_generation_prompt(
            SOURCE_BATON,
            validation_errors=[
                "shape_or_size[1].target_attribute must be a short attribute phrase"
            ],
            previous_response='{"shape_or_size":[{"target_attribute":"cut in half","rationale":"Visible."}]}',
        )

        self.assertIn("Previous response validation errors:", prompt)
        self.assertIn("shape_or_size[1].target_attribute", prompt)
        self.assertIn("cut in half", prompt)
        self.assertIn("Correct the schema and constraints", prompt)


class AttributeParseAndValidationTests(unittest.TestCase):
    def test_parse_model_json_accepts_plain_and_fenced_json(self) -> None:
        self.assertEqual(
            core.parse_model_json(json.dumps(VALID_MODEL_ATTRIBUTE_RECORD)),
            VALID_MODEL_ATTRIBUTE_RECORD,
        )
        fenced = "```json\n" + json.dumps(VALID_MODEL_ATTRIBUTE_RECORD) + "\n```"
        self.assertEqual(core.parse_model_json(fenced), VALID_MODEL_ATTRIBUTE_RECORD)

    def test_validate_attribute_record_accepts_valid_record(self) -> None:
        validated = core.validate_attribute_record(
            VALID_MODEL_ATTRIBUTE_RECORD, SOURCE_BATON
        )

        self.assertEqual(validated, VALID_CANONICAL_ATTRIBUTE_RECORD)

    def test_validate_attribute_record_preserves_source_image_metadata_when_present(
        self,
    ) -> None:
        source = dict(
            SOURCE_BATON,
            source_image_id="00010__baton_01s__aaaa1111",
            image_path="/tmp/things/baton_01s.jpg",
        )

        validated = core.validate_attribute_record(VALID_MODEL_ATTRIBUTE_RECORD, source)

        self.assertEqual(validated["source_image_id"], "00010__baton_01s__aaaa1111")
        self.assertEqual(validated["image_path"], "/tmp/things/baton_01s.jpg")
        self.assertEqual(validated["concept_id"], "00010")
        self.assertEqual(validated["raw_concept"], "baton4")

    def test_validate_attribute_record_rejects_wrong_top_level_keys(self) -> None:
        record = clone_valid_attribute_record()
        record["extra"] = []

        with self.assertRaisesRegex(
            core.AttributeGenerationValidationError, "schema keys"
        ):
            core.validate_attribute_record(record, SOURCE_BATON)

    def test_validate_attribute_record_rejects_duplicate_target_attributes(
        self,
    ) -> None:
        record = clone_valid_attribute_record()
        record["texture_or_pattern"][0]["target_attribute"] = "red"

        with self.assertRaisesRegex(
            core.AttributeGenerationValidationError, "duplicate"
        ):
            core.validate_attribute_record(record, SOURCE_BATON)

    def test_validate_attribute_record_enforces_insufficient_attributes_for_empty_arrays(
        self,
    ) -> None:
        record = clone_valid_attribute_record()
        record["material_or_finish"] = []

        with self.assertRaisesRegex(
            core.AttributeGenerationValidationError, "insufficient_attributes"
        ):
            core.validate_attribute_record(record, SOURCE_BATON)

        record["insufficient_attributes"].append(
            {
                "attribute_type": "material_or_finish",
                "reason": "No reliable material edits are available.",
            }
        )
        validated = core.validate_attribute_record(record, SOURCE_BATON)
        self.assertEqual(validated["material_or_finish"], [])

    def test_build_reject_attribute_record_returns_empty_arrays_and_all_insufficient_reasons(
        self,
    ) -> None:
        source = json.loads(json.dumps(SOURCE_BATON))
        source["editability"]["attribute_edit"] = {
            "status": "reject",
            "reason": "The object is too small for reliable attribute edits.",
        }

        record = core.build_reject_attribute_record(source)

        for attribute_type in core.ATTRIBUTE_TYPES:
            self.assertEqual(record[attribute_type], [])
        self.assertEqual(
            [item["attribute_type"] for item in record["insufficient_attributes"]],
            list(core.ATTRIBUTE_TYPES),
        )
        validated = core.validate_attribute_record(record, source)
        self.assertEqual(validated["concept_id"], "00010")


class AttributeBatchTests(unittest.TestCase):
    def test_prepare_run_records_skips_existing_successes_and_applies_limit(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            output_dir = Path(tmp_dir_str)
            canonical = output_dir / core.CANONICAL_FILENAME
            core.append_jsonl(canonical, VALID_CANONICAL_ATTRIBUTE_RECORD)
            records = [
                SOURCE_BATON,
                dict(SOURCE_BATON, concept_id="00011", raw_concept="batter"),
                dict(SOURCE_BATON, concept_id="00012", raw_concept="beaver"),
            ]

            pending, skipped = core.prepare_run_records(
                records, canonical, force=False, limit=1
            )

        self.assertEqual(skipped, 1)
        self.assertEqual([record["concept_id"] for record in pending], ["00011"])

    def test_prepare_run_records_skips_completed_source_image_id_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            output_dir = Path(tmp_dir_str)
            canonical = output_dir / core.CANONICAL_FILENAME
            core.append_jsonl(
                canonical,
                dict(
                    VALID_CANONICAL_ATTRIBUTE_RECORD,
                    source_image_id="00010__baton_01s__aaaa1111",
                    image_path="/tmp/things/baton_01s.jpg",
                ),
            )
            records = [
                dict(
                    SOURCE_BATON,
                    source_image_id="00010__baton_01s__aaaa1111",
                    image_path="/tmp/things/baton_01s.jpg",
                ),
                dict(
                    SOURCE_BATON,
                    source_image_id="00010__baton_02s__bbbb2222",
                    image_path="/tmp/things/baton_02s.jpg",
                ),
            ]

            pending, skipped = core.prepare_run_records(
                records, canonical, force=False, limit=None
            )

        self.assertEqual(skipped, 1)
        self.assertEqual(
            [record["source_image_id"] for record in pending],
            ["00010__baton_02s__bbbb2222"],
        )

    def test_run_attribute_generation_batch_writes_canonical_and_raw_success(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            output_dir = Path(tmp_dir_str)
            responses = [json.dumps(VALID_MODEL_ATTRIBUTE_RECORD)]

            def infer_one(source_record, validation_errors, previous_response):
                self.assertEqual(source_record["concept_id"], "00010")
                self.assertEqual(validation_errors, [])
                self.assertIsNone(previous_response)
                return responses.pop(0)

            summary = core.run_attribute_generation_batch(
                [SOURCE_BATON],
                infer_one=infer_one,
                output_dir=output_dir,
                runtime=core.RuntimeConfig(
                    backend="internvl-local-chat",
                    model="OpenGVLab/InternVL3_5-38B",
                    gpus=[0, 1, 2, 3],
                    max_new_tokens=1024,
                ),
                retries=0,
                overwrite_output=False,
            )

            canonical_records = core.read_jsonl(output_dir / core.CANONICAL_FILENAME)
            raw_records = core.read_jsonl(output_dir / core.RAW_FILENAME)

        self.assertEqual(summary.succeeded, 1)
        self.assertEqual(canonical_records, [VALID_CANONICAL_ATTRIBUTE_RECORD])
        self.assertEqual(raw_records[0]["status"], "success")
        self.assertEqual(
            raw_records[0]["parsed_record"], VALID_CANONICAL_ATTRIBUTE_RECORD
        )

    def test_run_attribute_generation_batch_writes_source_image_metadata(self) -> None:
        source = dict(
            SOURCE_BATON,
            source_image_id="00010__baton_01s__aaaa1111",
            image_path="/tmp/things/baton_01s.jpg",
        )
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            output_dir = Path(tmp_dir_str)

            summary = core.run_attribute_generation_batch(
                [source],
                infer_one=lambda source_record, validation_errors, previous_response: (
                    json.dumps(VALID_MODEL_ATTRIBUTE_RECORD)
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
            canonical_records[0]["source_image_id"], "00010__baton_01s__aaaa1111"
        )
        self.assertEqual(
            canonical_records[0]["image_path"], "/tmp/things/baton_01s.jpg"
        )
        self.assertEqual(
            raw_records[0]["source_image_id"], "00010__baton_01s__aaaa1111"
        )

    def test_run_attribute_generation_batch_retries_then_succeeds_with_feedback(
        self,
    ) -> None:
        bad = json.dumps(dict(VALID_MODEL_ATTRIBUTE_RECORD, material_or_finish=[]))
        good = json.dumps(VALID_MODEL_ATTRIBUTE_RECORD)
        responses = [bad, good]
        validation_feedback = []

        def infer_one(source_record, validation_errors, previous_response):
            validation_feedback.append((list(validation_errors), previous_response))
            return responses.pop(0)

        with tempfile.TemporaryDirectory() as tmp_dir_str:
            summary = core.run_attribute_generation_batch(
                [SOURCE_BATON],
                infer_one=infer_one,
                output_dir=Path(tmp_dir_str),
                runtime=core.RuntimeConfig("internvl-local-chat", "model", [0], 1024),
                retries=1,
                overwrite_output=False,
            )

            raw_records = core.read_jsonl(Path(tmp_dir_str) / core.RAW_FILENAME)

        self.assertEqual(summary.succeeded, 1)
        self.assertEqual(raw_records[0]["attempt_count"], 2)
        self.assertEqual(validation_feedback[0], ([], None))
        self.assertIn("insufficient_attributes", validation_feedback[1][0][0])
        self.assertEqual(validation_feedback[1][1], bad)

    def test_run_attribute_generation_batch_short_circuits_reject_without_inference(
        self,
    ) -> None:
        source = json.loads(json.dumps(SOURCE_BATON))
        source["editability"]["attribute_edit"] = {
            "status": "reject",
            "reason": "The object is too small for reliable attribute edits.",
        }

        with tempfile.TemporaryDirectory() as tmp_dir_str:
            summary = core.run_attribute_generation_batch(
                [source],
                infer_one=lambda source_record, validation_errors, previous_response: (
                    self.fail("reject records must not call the model")
                ),
                output_dir=Path(tmp_dir_str),
                runtime=core.RuntimeConfig("internvl-local-chat", "model", [0], 1024),
                retries=0,
                overwrite_output=False,
            )
            raw_records = core.read_jsonl(Path(tmp_dir_str) / core.RAW_FILENAME)

        self.assertEqual(summary.succeeded, 1)
        self.assertEqual(raw_records[0]["status"], "success")
        self.assertEqual(raw_records[0]["generation_mode"], "deterministic_reject")
        self.assertEqual(raw_records[0]["attempt_count"], 0)


if __name__ == "__main__":
    unittest.main()
