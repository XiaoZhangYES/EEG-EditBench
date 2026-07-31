from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from construction.targets import replacement as core  # noqa: E402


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


class ReplacementConceptAndPromptTests(unittest.TestCase):
    def test_clean_replacement_concept_derives_readable_names(self) -> None:
        cases = {
            "aircraft_carrier": "aircraft carrier",
            "baseball_bat": "baseball bat",
            "baton4": "baton",
            "chest2": "chest",
            "pepper1": "pepper",
            "punch2": "punch",
            "t-shirt": "t-shirt",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(core.clean_replacement_concept(raw), expected)

    def test_build_allowed_replacement_concepts_preserves_order_and_deduplicates(
        self,
    ) -> None:
        manifest_records = [
            {
                "concept_id": "00001",
                "raw_concept": "aircraft_carrier",
                "image_path": "/tmp/a.jpg",
            },
            {
                "concept_id": "00002",
                "raw_concept": "baton4",
                "image_path": "/tmp/b.jpg",
            },
            {"concept_id": "00003", "raw_concept": "baton", "image_path": "/tmp/c.jpg"},
            {
                "concept_id": "00004",
                "raw_concept": "t-shirt",
                "image_path": "/tmp/d.jpg",
            },
        ]

        allowed = core.build_allowed_replacement_concepts(manifest_records)

        self.assertEqual(allowed, ["aircraft carrier", "baton", "t-shirt"])

    def test_build_allowed_for_source_excludes_current_clean_concept(self) -> None:
        allowed = ["aircraft carrier", "baton", "baseball bat", "banana"]

        filtered = core.build_allowed_for_source(SOURCE_BATON, allowed)

        self.assertEqual(filtered, ["aircraft carrier", "baseball bat", "banana"])

    def test_build_allowed_for_source_samples_deterministically_per_source(
        self,
    ) -> None:
        allowed = ["baton", *[f"concept {index}" for index in range(20)]]
        source_a = dict(SOURCE_BATON, source_image_id="00010__baton_01s__aaaa1111")
        source_b = dict(SOURCE_BATON, source_image_id="00010__baton_02s__bbbb2222")

        first = core.build_allowed_for_source(
            source_a, allowed, max_allowed_concepts=5, sampling_seed=7
        )
        second = core.build_allowed_for_source(
            source_a, allowed, max_allowed_concepts=5, sampling_seed=7
        )
        other_source = core.build_allowed_for_source(
            source_b, allowed, max_allowed_concepts=5, sampling_seed=7
        )

        self.assertEqual(first, second)
        self.assertEqual(len(first), 5)
        self.assertNotIn("baton", first)
        self.assertNotEqual(first, other_source)

    def test_prompt_contains_semantic_source_record_and_dynamic_allowed_list(
        self,
    ) -> None:
        allowed = ["baseball bat", "banana", "chopsticks"]

        prompt = core.build_replacement_generation_prompt(SOURCE_BATON, allowed)

        self.assertIn("A hand holding a yellow baton.", prompt)
        self.assertIn("status: accept", prompt)
        self.assertIn("reason: null", prompt)
        self.assertIn('"baseball bat"', prompt)
        self.assertIn('"banana"', prompt)
        self.assertIn('"chopsticks"', prompt)
        self.assertNotIn('"baton"', prompt)
        self.assertNotIn("concept_id:", prompt)
        self.assertNotIn("raw_concept:", prompt)
        self.assertNotIn("source_clean", prompt)
        self.assertNotIn('"concept_id"', prompt)
        self.assertNotIn('"raw_concept"', prompt)
        self.assertIn(
            "Use only the provided image understanding record as evidence", prompt
        )
        self.assertIn("Return valid JSON only", prompt)

    def test_prompt_includes_borderline_reason_when_present(self) -> None:
        source = json.loads(json.dumps(SOURCE_BATON))
        source["editability"]["semantic_replacement"] = {
            "status": "borderline",
            "reason": "The object is integrated with a surrounding support.",
        }

        prompt = core.build_replacement_generation_prompt(source, ["baseball bat"])

        self.assertIn("status: borderline", prompt)
        self.assertIn(
            "reason: The object is integrated with a surrounding support.", prompt
        )
        self.assertIn("Do not force any near, medium, or far candidates.", prompt)

    def test_prompt_includes_validation_feedback_for_retry(self) -> None:
        prompt = core.build_replacement_generation_prompt(
            SOURCE_BATON,
            ["baseball bat", "chopsticks", "banana"],
            validation_errors=[
                "far[1].concept must appear in allowed_replacement_concepts"
            ],
            previous_response='{"far":[{"concept":"book","rationale":"A distant object."}]}',
        )

        self.assertIn("Previous response validation errors:", prompt)
        self.assertIn(
            "far[1].concept must appear in allowed_replacement_concepts", prompt
        )
        self.assertIn('"concept":"book"', prompt)
        self.assertIn("Do not reuse any rejected concept string", prompt)


VALID_MODEL_REPLACEMENT_RECORD = {
    "near": [
        {
            "concept": "baseball bat",
            "rationale": "It is another elongated hand-held object with a similar grip and scale.",
        }
    ],
    "medium": [
        {
            "concept": "chopsticks",
            "rationale": "It is a different object family but remains slender, hand-held, and plausible in the grip.",
        }
    ],
    "far": [
        {
            "concept": "banana",
            "rationale": "It is semantically distant but can be held at a similar scale and position.",
        }
    ],
    "insufficient_levels": [],
}

VALID_CANONICAL_REPLACEMENT_RECORD = {
    "concept_id": "00010",
    "raw_concept": "baton4",
    **VALID_MODEL_REPLACEMENT_RECORD,
}


def clone_valid_replacement_record() -> dict:
    return json.loads(json.dumps(VALID_MODEL_REPLACEMENT_RECORD))


class ReplacementParseAndValidationTests(unittest.TestCase):
    def test_parse_model_json_accepts_plain_and_fenced_json(self) -> None:
        self.assertEqual(
            core.parse_model_json(json.dumps(VALID_MODEL_REPLACEMENT_RECORD)),
            VALID_MODEL_REPLACEMENT_RECORD,
        )
        fenced = "```json\n" + json.dumps(VALID_MODEL_REPLACEMENT_RECORD) + "\n```"
        self.assertEqual(core.parse_model_json(fenced), VALID_MODEL_REPLACEMENT_RECORD)

    def test_validate_replacement_record_accepts_valid_record(self) -> None:
        validated = core.validate_replacement_record(
            VALID_MODEL_REPLACEMENT_RECORD,
            SOURCE_BATON,
            ["baseball bat", "chopsticks", "banana"],
        )
        self.assertEqual(validated, VALID_CANONICAL_REPLACEMENT_RECORD)

    def test_validate_replacement_record_preserves_source_image_fields_when_present(
        self,
    ) -> None:
        source = dict(
            SOURCE_BATON,
            source_image_id="00010__baton_01s__aaaa1111",
            image_path="/data/train/00010_baton/baton_01s.jpg",
        )

        validated = core.validate_replacement_record(
            VALID_MODEL_REPLACEMENT_RECORD,
            source,
            ["baseball bat", "chopsticks", "banana"],
        )

        self.assertEqual(validated["source_image_id"], "00010__baton_01s__aaaa1111")
        self.assertEqual(
            validated["image_path"], "/data/train/00010_baton/baton_01s.jpg"
        )

    def test_validate_replacement_record_rejects_disallowed_concept(self) -> None:
        record = clone_valid_replacement_record()
        record["near"][0]["concept"] = "pointer stick"
        with self.assertRaisesRegex(
            core.ReplacementGenerationValidationError, "allowed_replacement_concepts"
        ):
            core.validate_replacement_record(
                record, SOURCE_BATON, ["baseball bat", "chopsticks", "banana"]
            )

    def test_validate_replacement_record_rejects_original_source_concept(self) -> None:
        record = clone_valid_replacement_record()
        record["near"][0]["concept"] = "baton"
        with self.assertRaisesRegex(
            core.ReplacementGenerationValidationError, "source concept"
        ):
            core.validate_replacement_record(
                record, SOURCE_BATON, ["baton", "chopsticks", "banana"]
            )

    def test_validate_replacement_record_rejects_duplicate_concepts_across_levels(
        self,
    ) -> None:
        record = clone_valid_replacement_record()
        record["far"][0]["concept"] = "baseball bat"
        with self.assertRaisesRegex(
            core.ReplacementGenerationValidationError, "duplicate"
        ):
            core.validate_replacement_record(
                record, SOURCE_BATON, ["baseball bat", "chopsticks", "banana"]
            )

    def test_validate_replacement_record_enforces_insufficient_levels_for_empty_arrays(
        self,
    ) -> None:
        record = clone_valid_replacement_record()
        record["medium"] = []
        with self.assertRaisesRegex(
            core.ReplacementGenerationValidationError, "insufficient_levels"
        ):
            core.validate_replacement_record(
                record, SOURCE_BATON, ["baseball bat", "chopsticks", "banana"]
            )

        record["insufficient_levels"] = [
            {
                "level": "medium",
                "reason": "No compatible medium candidates are available.",
            }
        ]
        validated = core.validate_replacement_record(
            record, SOURCE_BATON, ["baseball bat", "chopsticks", "banana"]
        )
        self.assertEqual(validated["medium"], [])

    def test_validate_replacement_record_rejects_insufficient_level_for_non_empty_array(
        self,
    ) -> None:
        record = clone_valid_replacement_record()
        record["insufficient_levels"] = [
            {"level": "near", "reason": "No near candidate."}
        ]
        with self.assertRaisesRegex(
            core.ReplacementGenerationValidationError, "non-empty"
        ):
            core.validate_replacement_record(
                record, SOURCE_BATON, ["baseball bat", "chopsticks", "banana"]
            )

    def test_build_reject_record_returns_empty_levels_and_all_insufficient_reasons(
        self,
    ) -> None:
        source = json.loads(json.dumps(SOURCE_BATON))
        source["editability"]["semantic_replacement"] = {
            "status": "reject",
            "reason": "The object is not reliably replaceable.",
        }

        record = core.build_reject_replacement_record(source)

        self.assertEqual(record["near"], [])
        self.assertEqual(record["medium"], [])
        self.assertEqual(record["far"], [])
        self.assertEqual(
            [item["level"] for item in record["insufficient_levels"]],
            ["near", "medium", "far"],
        )
        validated = core.validate_replacement_record(
            record, source, ["baseball bat", "banana"]
        )
        self.assertEqual(validated["concept_id"], "00010")
        self.assertEqual(validated["raw_concept"], "baton4")


class ReplacementBatchTests(unittest.TestCase):
    def test_prepare_run_records_skips_existing_successes_and_applies_limit(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            output_dir = Path(tmp_dir_str)
            canonical = output_dir / core.CANONICAL_FILENAME
            core.append_jsonl(canonical, VALID_CANONICAL_REPLACEMENT_RECORD)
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
        source_a = dict(SOURCE_BATON, source_image_id="00010__baton_01s__aaaa1111")
        source_b = dict(SOURCE_BATON, source_image_id="00010__baton_02s__bbbb2222")

        with tempfile.TemporaryDirectory() as tmp_dir_str:
            output_dir = Path(tmp_dir_str)
            canonical = output_dir / core.CANONICAL_FILENAME
            core.append_jsonl(
                canonical,
                {
                    **VALID_CANONICAL_REPLACEMENT_RECORD,
                    "source_image_id": "00010__baton_01s__aaaa1111",
                },
            )

            pending, skipped = core.prepare_run_records(
                [source_a, source_b], canonical, force=False, limit=None
            )

        self.assertEqual(skipped, 1)
        self.assertEqual(
            [record["source_image_id"] for record in pending],
            ["00010__baton_02s__bbbb2222"],
        )

    def test_run_replacement_generation_batch_writes_canonical_and_raw_success(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            output_dir = Path(tmp_dir_str)
            responses = [json.dumps(VALID_MODEL_REPLACEMENT_RECORD)]

            def infer_one(
                source_record, allowed_concepts, validation_errors, previous_response
            ):
                self.assertEqual(source_record["concept_id"], "00010")
                self.assertIn("baseball bat", allowed_concepts)
                self.assertEqual(validation_errors, [])
                self.assertIsNone(previous_response)
                return responses.pop(0)

            summary = core.run_replacement_generation_batch(
                [SOURCE_BATON],
                allowed_replacement_concepts=["baseball bat", "chopsticks", "banana"],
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
        self.assertEqual(canonical_records, [VALID_CANONICAL_REPLACEMENT_RECORD])
        self.assertEqual(raw_records[0]["status"], "success")
        self.assertEqual(
            raw_records[0]["parsed_record"], VALID_CANONICAL_REPLACEMENT_RECORD
        )
        self.assertEqual(
            raw_records[0]["allowed_replacement_concepts"],
            ["baseball bat", "chopsticks", "banana"],
        )

    def test_run_replacement_generation_batch_writes_source_image_id_to_canonical_and_raw(
        self,
    ) -> None:
        source = dict(
            SOURCE_BATON,
            source_image_id="00010__baton_01s__aaaa1111",
            image_path="/data/train/00010_baton/baton_01s.jpg",
        )

        with tempfile.TemporaryDirectory() as tmp_dir_str:
            output_dir = Path(tmp_dir_str)

            summary = core.run_replacement_generation_batch(
                [source],
                allowed_replacement_concepts=["baseball bat", "chopsticks", "banana"],
                infer_one=lambda source_record, allowed_concepts, validation_errors, previous_response: (
                    json.dumps(VALID_MODEL_REPLACEMENT_RECORD)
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
            canonical_records[0]["image_path"], "/data/train/00010_baton/baton_01s.jpg"
        )
        self.assertEqual(
            raw_records[0]["source_image_id"], "00010__baton_01s__aaaa1111"
        )
        self.assertEqual(
            raw_records[0]["parsed_record"]["source_image_id"],
            "00010__baton_01s__aaaa1111",
        )

    def test_run_replacement_generation_batch_retries_then_succeeds(self) -> None:
        bad = json.dumps(dict(VALID_MODEL_REPLACEMENT_RECORD, near=[]))
        good = json.dumps(VALID_MODEL_REPLACEMENT_RECORD)
        responses = [bad, good]
        validation_feedback = []

        def infer_one(
            source_record, allowed_concepts, validation_errors, previous_response
        ):
            validation_feedback.append((list(validation_errors), previous_response))
            return responses.pop(0)

        with tempfile.TemporaryDirectory() as tmp_dir_str:
            summary = core.run_replacement_generation_batch(
                [SOURCE_BATON],
                allowed_replacement_concepts=["baseball bat", "chopsticks", "banana"],
                infer_one=infer_one,
                output_dir=Path(tmp_dir_str),
                runtime=core.RuntimeConfig("internvl-local-chat", "model", [0], 1024),
                retries=1,
                overwrite_output=False,
            )

            raw_records = core.read_jsonl(Path(tmp_dir_str) / core.RAW_FILENAME)

        self.assertEqual(summary.succeeded, 1)
        self.assertEqual(raw_records[0]["attempt_count"], 2)
        self.assertEqual(raw_records[0]["errors"], [])
        self.assertEqual(validation_feedback[0], ([], None))
        self.assertIn("insufficient_levels", validation_feedback[1][0][0])
        self.assertEqual(validation_feedback[1][1], bad)

    def test_run_replacement_generation_batch_short_circuits_reject_without_inference(
        self,
    ) -> None:
        source = json.loads(json.dumps(SOURCE_BATON))
        source["editability"]["semantic_replacement"] = {
            "status": "reject",
            "reason": "The object is not reliable enough for replacement.",
        }

        with tempfile.TemporaryDirectory() as tmp_dir_str:
            summary = core.run_replacement_generation_batch(
                [source],
                allowed_replacement_concepts=["baseball bat", "banana"],
                infer_one=lambda source_record, allowed_concepts, validation_errors, previous_response: (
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
