from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from construction.targets import background as core  # noqa: E402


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


VALID_MODEL_BACKGROUND_RECORD = {
    "background_scene_edits": [
        {
            "target_scene": "concert stage",
            "rationale": (
                "A concert stage is clearly different from the blurred indoor background while still "
                "supporting a hand-held baton in a performance context."
            ),
        }
    ],
    "insufficient": {"reason": None},
}


VALID_CANONICAL_BACKGROUND_RECORD = {
    "concept_id": "00010",
    "raw_concept": "baton4",
    **VALID_MODEL_BACKGROUND_RECORD,
}


def clone_valid_background_record() -> dict:
    return json.loads(json.dumps(VALID_MODEL_BACKGROUND_RECORD))


class BackgroundPromptTests(unittest.TestCase):
    def test_prompt_contains_dynamic_source_preservation_constraints(self) -> None:
        prompt = core.build_background_generation_prompt(SOURCE_BATON)

        self.assertIn("source_preservation_constraints:", prompt)
        self.assertIn("main object to preserve: A hand holding a yellow baton.", prompt)
        self.assertIn(
            "semantic identity to preserve: A baton, typically used in marching bands",
            prompt,
        )
        self.assertIn(
            "visible attributes to preserve: The baton is yellow and cylindrical",
            prompt,
        )
        self.assertIn(
            "spatial and interaction structure to preserve: The baton is held horizontally",
            prompt,
        )
        self.assertIn(
            "original background to change away from: The background is blurred", prompt
        )
        self.assertIn("background_editability:", prompt)
        self.assertIn("status: accept", prompt)
        self.assertIn("reason: null", prompt)
        self.assertIn("exactly one target background scene", prompt)
        self.assertIn('"target_scene"', prompt)
        self.assertNotIn(
            "Do not choose a scene that would require changing the baton", prompt
        )
        self.assertNotIn("allowed_replacement_concepts", prompt)

    def test_prompt_includes_validation_feedback_for_retry(self) -> None:
        prompt = core.build_background_generation_prompt(
            SOURCE_BATON,
            validation_errors=["background_scene_edits must contain exactly one item"],
            previous_response='{"background_scene_edits":[],"insufficient":{"reason":null}}',
        )

        self.assertIn("Previous response validation errors:", prompt)
        self.assertIn("background_scene_edits must contain exactly one item", prompt)
        self.assertIn('"background_scene_edits":[]', prompt)
        self.assertIn("Correct the schema and constraints", prompt)


class BackgroundParseAndValidationTests(unittest.TestCase):
    def test_parse_model_json_accepts_plain_and_fenced_json(self) -> None:
        self.assertEqual(
            core.parse_model_json(json.dumps(VALID_MODEL_BACKGROUND_RECORD)),
            VALID_MODEL_BACKGROUND_RECORD,
        )
        fenced = "```json\n" + json.dumps(VALID_MODEL_BACKGROUND_RECORD) + "\n```"
        self.assertEqual(core.parse_model_json(fenced), VALID_MODEL_BACKGROUND_RECORD)

    def test_validate_background_record_accepts_valid_record(self) -> None:
        validated = core.validate_background_record(
            VALID_MODEL_BACKGROUND_RECORD, SOURCE_BATON
        )

        self.assertEqual(validated, VALID_CANONICAL_BACKGROUND_RECORD)

    def test_validate_background_record_preserves_train_source_identity(self) -> None:
        source = {
            **SOURCE_BATON,
            "source_image_id": "00010__baton_01s__aaaa1111",
            "image_path": "/tmp/train/baton_01s.jpg",
        }

        validated = core.validate_background_record(
            VALID_MODEL_BACKGROUND_RECORD, source
        )

        self.assertEqual(validated["source_image_id"], "00010__baton_01s__aaaa1111")
        self.assertEqual(validated["image_path"], "/tmp/train/baton_01s.jpg")

    def test_validate_background_record_rejects_wrong_top_level_keys(self) -> None:
        record = clone_valid_background_record()
        record["extra"] = []

        with self.assertRaisesRegex(
            core.BackgroundGenerationValidationError, "schema keys"
        ):
            core.validate_background_record(record, SOURCE_BATON)

    def test_validate_background_record_requires_exactly_one_edit_for_accept(
        self,
    ) -> None:
        record = clone_valid_background_record()
        record["background_scene_edits"] = []

        with self.assertRaisesRegex(
            core.BackgroundGenerationValidationError, "exactly one"
        ):
            core.validate_background_record(record, SOURCE_BATON)

        record = clone_valid_background_record()
        record["background_scene_edits"].append(
            {
                "target_scene": "music classroom",
                "rationale": "A music classroom is distinct from the current background and compatible with a baton.",
            }
        )
        with self.assertRaisesRegex(
            core.BackgroundGenerationValidationError, "exactly one"
        ):
            core.validate_background_record(record, SOURCE_BATON)

    def test_validate_background_record_requires_insufficient_reason_for_empty_borderline(
        self,
    ) -> None:
        source = json.loads(json.dumps(SOURCE_BATON))
        source["editability"]["background_edit"] = {
            "status": "borderline",
            "reason": "The foreground object boundaries are ambiguous.",
        }
        record = {
            "background_scene_edits": [],
            "insufficient": {
                "reason": "No reliable background-only scene edit can preserve the foreground."
            },
        }

        validated = core.validate_background_record(record, source)

        self.assertEqual(validated["background_scene_edits"], [])
        self.assertEqual(
            validated["insufficient"]["reason"], record["insufficient"]["reason"]
        )

    def test_build_reject_background_record_returns_empty_edits_and_reason(
        self,
    ) -> None:
        source = json.loads(json.dumps(SOURCE_BATON))
        source["editability"]["background_edit"] = {
            "status": "reject",
            "reason": "The background cannot be edited without altering the foreground object.",
        }

        record = core.build_reject_background_record(source)

        self.assertEqual(record["background_scene_edits"], [])
        self.assertEqual(
            record["insufficient"]["reason"],
            "The background cannot be edited without altering the foreground object.",
        )
        validated = core.validate_background_record(record, source)
        self.assertEqual(validated["concept_id"], "00010")


class BackgroundBatchTests(unittest.TestCase):
    def test_prepare_run_records_skips_existing_successes_and_applies_limit(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            output_dir = Path(tmp_dir_str)
            canonical = output_dir / core.CANONICAL_FILENAME
            core.append_jsonl(canonical, VALID_CANONICAL_BACKGROUND_RECORD)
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

    def test_prepare_run_records_uses_source_image_id_for_same_concept_train_resume(
        self,
    ) -> None:
        source_a = {**SOURCE_BATON, "source_image_id": "00010__baton_01s__aaaa1111"}
        source_b = {**SOURCE_BATON, "source_image_id": "00010__baton_02s__bbbb2222"}
        completed = {
            **VALID_CANONICAL_BACKGROUND_RECORD,
            "source_image_id": "00010__baton_01s__aaaa1111",
        }
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            canonical = Path(tmp_dir_str) / core.CANONICAL_FILENAME
            core.append_jsonl(canonical, completed)

            pending, skipped = core.prepare_run_records(
                [source_a, source_b], canonical, force=False, limit=None
            )

        self.assertEqual(skipped, 1)
        self.assertEqual(
            [record["source_image_id"] for record in pending],
            ["00010__baton_02s__bbbb2222"],
        )

    def test_run_background_generation_batch_writes_canonical_and_raw_success(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            output_dir = Path(tmp_dir_str)
            responses = [json.dumps(VALID_MODEL_BACKGROUND_RECORD)]

            def infer_one(source_record, validation_errors, previous_response):
                self.assertEqual(source_record["concept_id"], "00010")
                self.assertEqual(validation_errors, [])
                self.assertIsNone(previous_response)
                return responses.pop(0)

            summary = core.run_background_generation_batch(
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
        self.assertEqual(canonical_records, [VALID_CANONICAL_BACKGROUND_RECORD])
        self.assertEqual(raw_records[0]["status"], "success")
        self.assertEqual(
            raw_records[0]["parsed_record"], VALID_CANONICAL_BACKGROUND_RECORD
        )

    def test_run_background_generation_batch_writes_train_source_identity_to_canonical_and_raw(
        self,
    ) -> None:
        source = {
            **SOURCE_BATON,
            "source_image_id": "00010__baton_01s__aaaa1111",
            "image_path": "/tmp/train/baton_01s.jpg",
        }
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            output_dir = Path(tmp_dir_str)

            summary = core.run_background_generation_batch(
                [source],
                infer_one=lambda source_record, validation_errors, previous_response: (
                    json.dumps(VALID_MODEL_BACKGROUND_RECORD)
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
        self.assertEqual(canonical_records[0]["image_path"], "/tmp/train/baton_01s.jpg")
        self.assertEqual(
            raw_records[0]["source_image_id"], "00010__baton_01s__aaaa1111"
        )
        self.assertEqual(raw_records[0]["image_path"], "/tmp/train/baton_01s.jpg")

    def test_run_background_generation_batch_retries_then_succeeds_with_feedback(
        self,
    ) -> None:
        bad = json.dumps(
            {"background_scene_edits": [], "insufficient": {"reason": None}}
        )
        good = json.dumps(VALID_MODEL_BACKGROUND_RECORD)
        responses = [bad, good]
        validation_feedback = []

        def infer_one(source_record, validation_errors, previous_response):
            validation_feedback.append((list(validation_errors), previous_response))
            return responses.pop(0)

        with tempfile.TemporaryDirectory() as tmp_dir_str:
            summary = core.run_background_generation_batch(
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
        self.assertIn("exactly one", validation_feedback[1][0][0])
        self.assertEqual(validation_feedback[1][1], bad)

    def test_run_background_generation_batch_short_circuits_reject_without_inference(
        self,
    ) -> None:
        source = json.loads(json.dumps(SOURCE_BATON))
        source["editability"]["background_edit"] = {
            "status": "reject",
            "reason": "The background is not separable from the foreground.",
        }

        with tempfile.TemporaryDirectory() as tmp_dir_str:
            summary = core.run_background_generation_batch(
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
