from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from construction.edit_prompts import replacement as core  # noqa: E402


SOURCE_BASEBALL_BAT = {
    "concept_id": "00006",
    "raw_concept": "baseball_bat",
    "main_object_description": "Two black baseball bats with yellow text and labels.",
    "semantic_description": "The objects are baseball bats, used in the sport of baseball for hitting the ball.",
    "attribute_description": "The bats are black with yellow text and labels, smooth in texture, and cylindrical in shape.",
    "spatial_description": "The bats are positioned parallel to each other on a grassy surface, with one slightly overlapping the other.",
    "background_description": "The bats are placed on a green grassy surface, which appears to be artificial turf.",
    "editability": {
        "semantic_replacement": {"status": "accept", "reason": None},
        "attribute_edit": {"status": "accept", "reason": None},
        "background_edit": {"status": "accept", "reason": None},
        "removal_edit": {"status": "accept", "reason": None},
    },
}


TARGET_BANANA = {
    "concept_id": "00005",
    "raw_concept": "banana",
    "main_object_description": "A bunch of ripe bananas with some brown spots.",
    "semantic_description": "A fruit commonly consumed as a snack or used in cooking.",
    "attribute_description": "Yellow with brown spots, smooth texture, curved shape.",
    "spatial_description": "The bananas are placed on a small plate, centered in the image, with no significant occlusion.",
    "background_description": "The background consists of white tiled walls and a white surface, likely a kitchen counter.",
    "editability": {
        "semantic_replacement": {"status": "accept", "reason": None},
        "attribute_edit": {"status": "accept", "reason": None},
        "background_edit": {"status": "accept", "reason": None},
        "removal_edit": {"status": "accept", "reason": None},
    },
}


REPLACEMENT_RECORD = {
    "concept_id": "00006",
    "raw_concept": "baseball_bat",
    "near": [],
    "medium": [],
    "far": [
        {
            "concept": "banana",
            "rationale": "A banana is semantically distant but can be placed similarly on a grassy surface.",
        }
    ],
    "insufficient_levels": [
        {"level": "near", "reason": "No near replacement is needed for this test."},
        {"level": "medium", "reason": "No medium replacement is needed for this test."},
    ],
}


MANIFEST_RECORDS = [
    {
        "concept_id": "00006",
        "raw_concept": "baseball_bat",
        "image_path": "/data/images/00006_baseball_bat/baseball_bat_10s.jpg",
    },
    {
        "concept_id": "00005",
        "raw_concept": "banana",
        "image_path": "/data/images/00005_banana/banana_09s.jpg",
    },
]


VALID_MODEL_RECORD = {
    "edit_prompt": (
        "Replace the two black baseball bats on the green artificial grass with ripe yellow bananas. "
        "Make the replacement clearly recognizable as bananas with curved shapes and smooth yellow peels, "
        "while preserving the original grassy background, parallel placement, overlap, lighting, shadows, and image style."
    )
}


class ReplacementPromptJobTests(unittest.TestCase):
    def test_build_prompt_jobs_expands_replacement_targets_for_source_only_prompts(
        self,
    ) -> None:
        jobs = core.build_replacement_prompt_jobs(
            source_records=[SOURCE_BASEBALL_BAT, TARGET_BANANA],
            replacement_records=[REPLACEMENT_RECORD],
            manifest_records=MANIFEST_RECORDS,
        )

        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0]["concept_id"], "00006")
        self.assertEqual(
            jobs[0]["image_path"],
            "/data/images/00006_baseball_bat/baseball_bat_10s.jpg",
        )
        self.assertEqual(jobs[0]["target"]["distance_level"], "far")
        self.assertEqual(jobs[0]["target"]["target_concept"], "banana")
        self.assertNotIn("target_image_path", jobs[0]["target"])
        self.assertEqual(
            jobs[0]["source_record"]["main_object_description"],
            SOURCE_BASEBALL_BAT["main_object_description"],
        )
        self.assertEqual(
            jobs[0]["target_record"]["attribute_description"],
            TARGET_BANANA["attribute_description"],
        )

    def test_build_prompt_jobs_preserves_same_concept_source_images_independently(
        self,
    ) -> None:
        source_a = dict(
            SOURCE_BASEBALL_BAT,
            source_image_id="00006__baseball_bat_01s__aaaa1111",
            main_object_description="First train image shows one baseball bat on grass.",
        )
        source_b = dict(
            SOURCE_BASEBALL_BAT,
            source_image_id="00006__baseball_bat_02s__bbbb2222",
            main_object_description="Second train image shows two baseball bats on grass.",
        )
        replacement_a = dict(
            REPLACEMENT_RECORD, source_image_id="00006__baseball_bat_01s__aaaa1111"
        )
        replacement_b = dict(
            REPLACEMENT_RECORD, source_image_id="00006__baseball_bat_02s__bbbb2222"
        )
        manifest_records = [
            {
                **MANIFEST_RECORDS[0],
                "source_image_id": "00006__baseball_bat_01s__aaaa1111",
                "image_path": "/data/train/00006_baseball_bat/baseball_bat_01s.jpg",
            },
            {
                **MANIFEST_RECORDS[0],
                "source_image_id": "00006__baseball_bat_02s__bbbb2222",
                "image_path": "/data/train/00006_baseball_bat/baseball_bat_02s.jpg",
            },
            MANIFEST_RECORDS[1],
        ]

        jobs = core.build_replacement_prompt_jobs(
            source_records=[source_a, source_b, TARGET_BANANA],
            replacement_records=[replacement_a, replacement_b],
            manifest_records=manifest_records,
        )

        self.assertEqual(len(jobs), 2)
        self.assertEqual(
            [job["source_image_id"] for job in jobs],
            ["00006__baseball_bat_01s__aaaa1111", "00006__baseball_bat_02s__bbbb2222"],
        )
        self.assertEqual(
            [job["image_path"] for job in jobs],
            [
                "/data/train/00006_baseball_bat/baseball_bat_01s.jpg",
                "/data/train/00006_baseball_bat/baseball_bat_02s.jpg",
            ],
        )
        self.assertEqual(
            jobs[0]["source_record"]["main_object_description"],
            source_a["main_object_description"],
        )
        self.assertEqual(
            jobs[1]["source_record"]["main_object_description"],
            source_b["main_object_description"],
        )

    def test_build_prompt_jobs_fails_when_target_reference_context_is_missing(
        self,
    ) -> None:
        with self.assertRaisesRegex(
            core.ReplacementPromptGenerationError, "target source-understanding record"
        ):
            core.build_replacement_prompt_jobs(
                source_records=[SOURCE_BASEBALL_BAT],
                replacement_records=[REPLACEMENT_RECORD],
                manifest_records=MANIFEST_RECORDS,
            )

    def test_build_prompt_jobs_tracks_existing_target_image_path_without_requiring_it(
        self,
    ) -> None:
        replacement_record = json.loads(json.dumps(REPLACEMENT_RECORD))
        replacement_record["far"][0]["target_image_path"] = (
            "/data/train/00005_banana/banana_09s.jpg"
        )

        jobs = core.build_replacement_prompt_jobs(
            source_records=[SOURCE_BASEBALL_BAT, TARGET_BANANA],
            replacement_records=[replacement_record],
            manifest_records=MANIFEST_RECORDS,
        )

        self.assertEqual(
            jobs[0]["target"]["target_image_path"],
            "/data/train/00005_banana/banana_09s.jpg",
        )

    def test_prepare_prompt_jobs_skips_existing_successes_and_applies_limit(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            output_dir = Path(tmp_dir_str)
            canonical = output_dir / core.CANONICAL_FILENAME
            core.append_jsonl(
                canonical,
                {
                    "concept_id": "00006",
                    "image_path": "/data/images/00006_baseball_bat/baseball_bat_10s.jpg",
                    "raw_concept": "baseball_bat",
                    "edit_type": "replacement",
                    "target": {
                        "distance_level": "far",
                        "target_concept": "banana",
                    },
                    "schema_version": core.SCHEMA_VERSION,
                    "conditioning_mode": "source-only",
                    "edit_prompt": "already done",
                },
            )
            jobs = core.build_replacement_prompt_jobs(
                source_records=[SOURCE_BASEBALL_BAT, TARGET_BANANA],
                replacement_records=[REPLACEMENT_RECORD],
                manifest_records=MANIFEST_RECORDS,
            )
            jobs.append(
                {
                    **jobs[0],
                    "target": {
                        **jobs[0]["target"],
                        "distance_level": "medium",
                    },
                }
            )

            pending, skipped = core.prepare_prompt_jobs(
                jobs, canonical, force=False, limit=1
            )

        self.assertEqual(skipped, 1)
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["target"]["distance_level"], "medium")

    def test_prepare_prompt_jobs_skips_completed_source_image_id_only(self) -> None:
        jobs = [
            {
                "concept_id": "00006",
                "source_image_id": "00006__baseball_bat_01s__aaaa1111",
                "image_path": "/data/train/00006_baseball_bat/baseball_bat_01s.jpg",
                "raw_concept": "baseball_bat",
                "edit_type": "replacement",
                "target": {"distance_level": "far", "target_concept": "banana"},
                "source_record": SOURCE_BASEBALL_BAT,
                "target_record": TARGET_BANANA,
            },
            {
                "concept_id": "00006",
                "source_image_id": "00006__baseball_bat_02s__bbbb2222",
                "image_path": "/data/train/00006_baseball_bat/baseball_bat_02s.jpg",
                "raw_concept": "baseball_bat",
                "edit_type": "replacement",
                "target": {"distance_level": "far", "target_concept": "banana"},
                "source_record": SOURCE_BASEBALL_BAT,
                "target_record": TARGET_BANANA,
            },
        ]

        with tempfile.TemporaryDirectory() as tmp_dir_str:
            canonical = Path(tmp_dir_str) / core.CANONICAL_FILENAME
            core.append_jsonl(
                canonical,
                {
                    "concept_id": "00006",
                    "source_image_id": "00006__baseball_bat_01s__aaaa1111",
                    "image_path": "/data/train/00006_baseball_bat/baseball_bat_01s.jpg",
                    "raw_concept": "baseball_bat",
                    "edit_type": "replacement",
                    "schema_version": core.SCHEMA_VERSION,
                    "conditioning_mode": "source-only",
                    "target": {"distance_level": "far", "target_concept": "banana"},
                    "edit_prompt": "already done",
                },
            )

            pending, skipped = core.prepare_prompt_jobs(
                jobs, canonical, force=False, limit=None
            )

        self.assertEqual(skipped, 1)
        self.assertEqual(
            [job["source_image_id"] for job in pending],
            ["00006__baseball_bat_02s__bbbb2222"],
        )


class ReplacementPromptAndValidationTests(unittest.TestCase):
    def test_agent_prompt_uses_source_background_and_target_description_only(
        self,
    ) -> None:
        job = core.build_replacement_prompt_jobs(
            source_records=[SOURCE_BASEBALL_BAT, TARGET_BANANA],
            replacement_records=[REPLACEMENT_RECORD],
            manifest_records=MANIFEST_RECORDS,
        )[0]

        prompt = core.build_replacement_prompt_generation_prompt(job)

        self.assertIn("exactly one image", prompt)
        self.assertIn("source image", prompt)
        self.assertIn("green grassy surface", prompt)
        self.assertIn("target concept", prompt)
        self.assertIn("Yellow with brown spots", prompt)
        self.assertNotIn("second image", prompt.lower())
        self.assertNotIn("reference image", prompt.lower())
        self.assertNotIn("white tiled walls", prompt)
        self.assertNotIn("small plate", prompt)
        self.assertIn('"edit_prompt"', prompt)
        self.assertNotIn('"rationale"', prompt)

    def test_validate_model_record_accepts_minimal_schema_and_returns_canonical_record(
        self,
    ) -> None:
        job = core.build_replacement_prompt_jobs(
            source_records=[SOURCE_BASEBALL_BAT, TARGET_BANANA],
            replacement_records=[REPLACEMENT_RECORD],
            manifest_records=MANIFEST_RECORDS,
        )[0]

        validated = core.validate_replacement_prompt_record(VALID_MODEL_RECORD, job)

        self.assertEqual(
            validated,
            {
                "concept_id": "00006",
                "image_path": "/data/images/00006_baseball_bat/baseball_bat_10s.jpg",
                "raw_concept": "baseball_bat",
                "edit_type": "replacement",
                "schema_version": core.SCHEMA_VERSION,
                "conditioning_mode": "source-only",
                "target": {
                    "distance_level": "far",
                    "target_concept": "banana",
                },
                "edit_prompt": VALID_MODEL_RECORD["edit_prompt"],
            },
        )

    def test_validate_model_record_preserves_source_image_id_and_target_image_path_when_present(
        self,
    ) -> None:
        job = core.build_replacement_prompt_jobs(
            source_records=[
                dict(
                    SOURCE_BASEBALL_BAT,
                    source_image_id="00006__baseball_bat_01s__aaaa1111",
                ),
                TARGET_BANANA,
            ],
            replacement_records=[
                {
                    **REPLACEMENT_RECORD,
                    "source_image_id": "00006__baseball_bat_01s__aaaa1111",
                    "far": [
                        {
                            "concept": "banana",
                            "rationale": "A distant but plausible replacement.",
                            "target_image_path": "/data/train/00005_banana/banana_09s.jpg",
                        }
                    ],
                }
            ],
            manifest_records=[
                {
                    **MANIFEST_RECORDS[0],
                    "source_image_id": "00006__baseball_bat_01s__aaaa1111",
                },
                MANIFEST_RECORDS[1],
            ],
        )[0]

        validated = core.validate_replacement_prompt_record(VALID_MODEL_RECORD, job)

        self.assertEqual(
            validated["source_image_id"], "00006__baseball_bat_01s__aaaa1111"
        )
        self.assertEqual(
            validated["target"]["target_image_path"],
            "/data/train/00005_banana/banana_09s.jpg",
        )

    def test_validate_model_record_rejects_extra_fields(self) -> None:
        job = core.build_replacement_prompt_jobs(
            source_records=[SOURCE_BASEBALL_BAT, TARGET_BANANA],
            replacement_records=[REPLACEMENT_RECORD],
            manifest_records=MANIFEST_RECORDS,
        )[0]

        with self.assertRaisesRegex(
            core.ReplacementPromptGenerationValidationError, "schema keys"
        ):
            core.validate_replacement_prompt_record(
                {"edit_prompt": "x", "rationale": "extra"}, job
            )

    def test_parse_model_json_accepts_plain_and_fenced_json(self) -> None:
        self.assertEqual(
            core.parse_model_json(json.dumps(VALID_MODEL_RECORD)), VALID_MODEL_RECORD
        )
        fenced = "```json\n" + json.dumps(VALID_MODEL_RECORD) + "\n```"
        self.assertEqual(core.parse_model_json(fenced), VALID_MODEL_RECORD)


class ReplacementPromptBatchTests(unittest.TestCase):
    def test_run_replacement_prompt_generation_batch_writes_canonical_and_raw_success(
        self,
    ) -> None:
        job = core.build_replacement_prompt_jobs(
            source_records=[SOURCE_BASEBALL_BAT, TARGET_BANANA],
            replacement_records=[REPLACEMENT_RECORD],
            manifest_records=MANIFEST_RECORDS,
        )[0]

        with tempfile.TemporaryDirectory() as tmp_dir_str:
            output_dir = Path(tmp_dir_str)

            def infer_one(prompt_job, validation_errors, previous_response):
                self.assertEqual(prompt_job["concept_id"], "00006")
                self.assertEqual(prompt_job["target"]["target_concept"], "banana")
                self.assertEqual(validation_errors, [])
                self.assertIsNone(previous_response)
                return json.dumps(VALID_MODEL_RECORD)

            summary = core.run_replacement_prompt_generation_batch(
                [job],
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
        self.assertEqual(canonical_records[0]["schema_version"], core.SCHEMA_VERSION)
        self.assertEqual(canonical_records[0]["conditioning_mode"], "source-only")
        self.assertNotIn("target_image_path", canonical_records[0]["target"])
        self.assertEqual(
            canonical_records[0]["edit_prompt"], VALID_MODEL_RECORD["edit_prompt"]
        )
        self.assertEqual(raw_records[0]["status"], "success")
        self.assertEqual(raw_records[0]["parsed_record"], canonical_records[0])

    def test_run_replacement_prompt_generation_batch_writes_source_image_id_to_canonical_and_raw(
        self,
    ) -> None:
        job = core.build_replacement_prompt_jobs(
            source_records=[
                dict(
                    SOURCE_BASEBALL_BAT,
                    source_image_id="00006__baseball_bat_01s__aaaa1111",
                ),
                TARGET_BANANA,
            ],
            replacement_records=[
                dict(
                    REPLACEMENT_RECORD,
                    source_image_id="00006__baseball_bat_01s__aaaa1111",
                )
            ],
            manifest_records=[
                {
                    **MANIFEST_RECORDS[0],
                    "source_image_id": "00006__baseball_bat_01s__aaaa1111",
                },
                MANIFEST_RECORDS[1],
            ],
        )[0]

        with tempfile.TemporaryDirectory() as tmp_dir_str:
            output_dir = Path(tmp_dir_str)

            summary = core.run_replacement_prompt_generation_batch(
                [job],
                infer_one=lambda prompt_job, validation_errors, previous_response: (
                    json.dumps(VALID_MODEL_RECORD)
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
            canonical_records[0]["source_image_id"], "00006__baseball_bat_01s__aaaa1111"
        )
        self.assertEqual(
            raw_records[0]["source_image_id"], "00006__baseball_bat_01s__aaaa1111"
        )
        self.assertEqual(
            raw_records[0]["parsed_record"]["source_image_id"],
            "00006__baseball_bat_01s__aaaa1111",
        )

    def test_run_replacement_prompt_generation_batch_retries_with_feedback(
        self,
    ) -> None:
        job = core.build_replacement_prompt_jobs(
            source_records=[SOURCE_BASEBALL_BAT, TARGET_BANANA],
            replacement_records=[REPLACEMENT_RECORD],
            manifest_records=MANIFEST_RECORDS,
        )[0]
        bad = json.dumps({"edit_prompt": ""})
        good = json.dumps(VALID_MODEL_RECORD)
        responses = [bad, good]
        feedback = []

        def infer_one(prompt_job, validation_errors, previous_response):
            feedback.append((list(validation_errors), previous_response))
            return responses.pop(0)

        with tempfile.TemporaryDirectory() as tmp_dir_str:
            summary = core.run_replacement_prompt_generation_batch(
                [job],
                infer_one=infer_one,
                output_dir=Path(tmp_dir_str),
                runtime=core.RuntimeConfig("internvl-local-chat", "model", [0], 1024),
                retries=1,
                overwrite_output=False,
            )

            raw_records = core.read_jsonl(Path(tmp_dir_str) / core.RAW_FILENAME)

        self.assertEqual(summary.succeeded, 1)
        self.assertEqual(raw_records[0]["attempt_count"], 2)
        self.assertEqual(feedback[0], ([], None))
        self.assertIn("edit_prompt", feedback[1][0][0])
        self.assertEqual(feedback[1][1], bad)


if __name__ == "__main__":
    unittest.main()
