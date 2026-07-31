from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from construction.edit_prompts import removal as core  # noqa: E402


SOURCE_TOP_HAT = {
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


REMOVAL_RECORD = {
    "concept_id": "00187",
    "raw_concept": "top_hat",
    "removal_edits": [
        {
            "removal_target": "the complete black top hat itself",
            "fill_strategy": (
                "reconstruct the visible red velvet chair area behind the hat while preserving "
                "the cane and gloves as companion props"
            ),
            "rationale": "The top hat is a clear removable main subject.",
        }
    ],
    "insufficient": {"reason": None},
}


MANIFEST_RECORDS = [
    {
        "concept_id": "00187",
        "raw_concept": "top_hat",
        "image_path": "/data/images/00187_top_hat/top_hat_01s.jpg",
    }
]


SOURCE_TOP_HAT_01 = dict(SOURCE_TOP_HAT, source_image_id="00187__top_hat_01s__aaaa1111")
SOURCE_TOP_HAT_02 = dict(
    SOURCE_TOP_HAT,
    source_image_id="00187__top_hat_02s__bbbb2222",
    main_object_description="A black top hat displayed on a wooden shelf.",
    spatial_description="The hat is centered on a shelf, with a scarf hanging nearby.",
    background_description="The scene features a warm wooden shelf in a studio corner.",
)


REMOVAL_RECORD_01 = dict(REMOVAL_RECORD, source_image_id="00187__top_hat_01s__aaaa1111")
REMOVAL_RECORD_02 = dict(REMOVAL_RECORD, source_image_id="00187__top_hat_02s__bbbb2222")


MANIFEST_RECORDS_TRAIN = [
    {
        "source_image_id": "00187__top_hat_01s__aaaa1111",
        "concept_id": "00187",
        "raw_concept": "top_hat",
        "image_path": "/data/images/00187_top_hat/top_hat_01s.jpg",
    },
    {
        "source_image_id": "00187__top_hat_02s__bbbb2222",
        "concept_id": "00187",
        "raw_concept": "top_hat",
        "image_path": "/data/images/00187_top_hat/top_hat_02s.jpg",
    },
]


VALID_MODEL_RECORD = {
    "edit_prompt": (
        "The source image is the canvas. Remove only the complete black top hat itself. "
        "Reconstruct the visible red velvet chair area behind the hat while preserving the cane, "
        "gloves, chair, camera angle, lighting, composition, and image style. Do not add a replacement object."
    )
}


class RemovalPromptJobTests(unittest.TestCase):
    def test_build_prompt_jobs_expands_non_empty_removal_targets(self) -> None:
        jobs = core.build_removal_prompt_jobs(
            source_records=[SOURCE_TOP_HAT],
            removal_records=[REMOVAL_RECORD],
            manifest_records=MANIFEST_RECORDS,
        )

        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0]["concept_id"], "00187")
        self.assertEqual(
            jobs[0]["image_path"], "/data/images/00187_top_hat/top_hat_01s.jpg"
        )
        self.assertEqual(
            jobs[0]["target"],
            {
                "removal_target": "the complete black top hat itself",
                "fill_strategy": (
                    "reconstruct the visible red velvet chair area behind the hat while preserving "
                    "the cane and gloves as companion props"
                ),
            },
        )

    def test_build_prompt_jobs_skips_empty_removal_edits(self) -> None:
        record = {
            "concept_id": "00187",
            "raw_concept": "top_hat",
            "removal_edits": [],
            "insufficient": {"reason": "The main subject is not separable."},
        }

        jobs = core.build_removal_prompt_jobs(
            source_records=[SOURCE_TOP_HAT],
            removal_records=[record],
            manifest_records=MANIFEST_RECORDS,
        )

        self.assertEqual(jobs, [])

    def test_build_prompt_jobs_preserves_source_image_id_for_same_concept_train_images(
        self,
    ) -> None:
        jobs = core.build_removal_prompt_jobs(
            source_records=[SOURCE_TOP_HAT_01, SOURCE_TOP_HAT_02],
            removal_records=[REMOVAL_RECORD_01, REMOVAL_RECORD_02],
            manifest_records=MANIFEST_RECORDS_TRAIN,
        )

        self.assertEqual(len(jobs), 2)
        self.assertEqual(
            [(job["source_image_id"], job["image_path"]) for job in jobs],
            [
                (
                    "00187__top_hat_01s__aaaa1111",
                    "/data/images/00187_top_hat/top_hat_01s.jpg",
                ),
                (
                    "00187__top_hat_02s__bbbb2222",
                    "/data/images/00187_top_hat/top_hat_02s.jpg",
                ),
            ],
        )

    def test_build_prompt_jobs_rejects_ambiguous_same_concept_without_source_image_id(
        self,
    ) -> None:
        with self.assertRaisesRegex(
            core.RemovalPromptGenerationError,
            "ambiguous source concept_id.*source_image_id",
        ):
            core.build_removal_prompt_jobs(
                source_records=[SOURCE_TOP_HAT_01, SOURCE_TOP_HAT_02],
                removal_records=[REMOVAL_RECORD],
                manifest_records=MANIFEST_RECORDS_TRAIN,
            )

    def test_prepare_prompt_jobs_skips_existing_successes(self) -> None:
        jobs = core.build_removal_prompt_jobs(
            source_records=[SOURCE_TOP_HAT],
            removal_records=[REMOVAL_RECORD],
            manifest_records=MANIFEST_RECORDS,
        )
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            canonical = Path(tmp_dir_str) / core.CANONICAL_FILENAME
            core.append_jsonl(
                canonical,
                {
                    "concept_id": "00187",
                    "image_path": "/data/images/00187_top_hat/top_hat_01s.jpg",
                    "raw_concept": "top_hat",
                    "edit_type": "removal",
                    "target": {
                        "removal_target": "the complete black top hat itself",
                        "fill_strategy": (
                            "reconstruct the visible red velvet chair area behind the hat while preserving "
                            "the cane and gloves as companion props"
                        ),
                    },
                    "edit_prompt": "already generated",
                },
            )

            pending, skipped = core.prepare_prompt_jobs(
                jobs, canonical, force=False, limit=None
            )

        self.assertEqual(skipped, 1)
        self.assertEqual(pending, [])

    def test_prepare_prompt_jobs_uses_source_image_id_for_same_concept_train_images(
        self,
    ) -> None:
        jobs = core.build_removal_prompt_jobs(
            source_records=[SOURCE_TOP_HAT_01, SOURCE_TOP_HAT_02],
            removal_records=[REMOVAL_RECORD_01, REMOVAL_RECORD_02],
            manifest_records=MANIFEST_RECORDS_TRAIN,
        )
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            canonical = Path(tmp_dir_str) / core.CANONICAL_FILENAME
            core.append_jsonl(
                canonical,
                {
                    "source_image_id": "00187__top_hat_01s__aaaa1111",
                    "concept_id": "00187",
                    "image_path": "/data/images/00187_top_hat/top_hat_01s.jpg",
                    "raw_concept": "top_hat",
                    "edit_type": "removal",
                    "target": jobs[0]["target"],
                    "edit_prompt": "already generated",
                },
            )

            pending, skipped = core.prepare_prompt_jobs(
                jobs, canonical, force=False, limit=None
            )

        self.assertEqual(skipped, 1)
        self.assertEqual(
            [job["source_image_id"] for job in pending],
            ["00187__top_hat_02s__bbbb2222"],
        )


class RemovalPromptAndValidationTests(unittest.TestCase):
    def test_agent_prompt_contains_removal_only_constraints(self) -> None:
        job = core.build_removal_prompt_jobs(
            source_records=[SOURCE_TOP_HAT],
            removal_records=[REMOVAL_RECORD],
            manifest_records=MANIFEST_RECORDS,
        )[0]

        prompt = core.build_removal_prompt_generation_prompt(job)

        self.assertIn("source image is the canvas", prompt)
        self.assertIn("Remove only the complete main visual subject itself", prompt)
        self.assertIn("the complete black top hat itself", prompt)
        self.assertIn(
            "Preserve companion props, supporting surfaces, background objects, and scene context",
            prompt,
        )
        self.assertIn("cane and gloves", prompt)
        self.assertIn("Do not add a replacement object", prompt)
        self.assertIn('"edit_prompt"', prompt)
        self.assertNotIn('"rationale"', prompt)

    def test_validate_model_record_returns_canonical_record(self) -> None:
        job = core.build_removal_prompt_jobs(
            source_records=[SOURCE_TOP_HAT],
            removal_records=[REMOVAL_RECORD],
            manifest_records=MANIFEST_RECORDS,
        )[0]

        validated = core.validate_removal_prompt_record(VALID_MODEL_RECORD, job)

        self.assertEqual(
            validated,
            {
                "concept_id": "00187",
                "image_path": "/data/images/00187_top_hat/top_hat_01s.jpg",
                "raw_concept": "top_hat",
                "edit_type": "removal",
                "target": {
                    "removal_target": "the complete black top hat itself",
                    "fill_strategy": (
                        "reconstruct the visible red velvet chair area behind the hat while preserving "
                        "the cane and gloves as companion props"
                    ),
                },
                "edit_prompt": VALID_MODEL_RECORD["edit_prompt"],
            },
        )

    def test_validate_model_record_preserves_source_image_id_when_present(self) -> None:
        job = core.build_removal_prompt_jobs(
            source_records=[SOURCE_TOP_HAT_01],
            removal_records=[REMOVAL_RECORD_01],
            manifest_records=[MANIFEST_RECORDS_TRAIN[0]],
        )[0]

        validated = core.validate_removal_prompt_record(VALID_MODEL_RECORD, job)

        self.assertEqual(validated["source_image_id"], "00187__top_hat_01s__aaaa1111")

    def test_validate_model_record_rejects_extra_fields(self) -> None:
        job = core.build_removal_prompt_jobs(
            source_records=[SOURCE_TOP_HAT],
            removal_records=[REMOVAL_RECORD],
            manifest_records=MANIFEST_RECORDS,
        )[0]

        with self.assertRaisesRegex(
            core.RemovalPromptGenerationValidationError, "schema keys"
        ):
            core.validate_removal_prompt_record(
                {"edit_prompt": "x", "rationale": "extra"}, job
            )

    def test_parse_model_json_accepts_plain_and_fenced_json(self) -> None:
        self.assertEqual(
            core.parse_model_json(json.dumps(VALID_MODEL_RECORD)), VALID_MODEL_RECORD
        )
        fenced = "```json\n" + json.dumps(VALID_MODEL_RECORD) + "\n```"
        self.assertEqual(core.parse_model_json(fenced), VALID_MODEL_RECORD)


class RemovalPromptBatchTests(unittest.TestCase):
    def test_run_removal_prompt_generation_batch_writes_canonical_and_raw_success(
        self,
    ) -> None:
        job = core.build_removal_prompt_jobs(
            source_records=[SOURCE_TOP_HAT],
            removal_records=[REMOVAL_RECORD],
            manifest_records=MANIFEST_RECORDS,
        )[0]

        with tempfile.TemporaryDirectory() as tmp_dir_str:
            output_dir = Path(tmp_dir_str)

            def infer_one(prompt_job, validation_errors, previous_response):
                self.assertEqual(
                    prompt_job["target"]["removal_target"],
                    "the complete black top hat itself",
                )
                self.assertEqual(validation_errors, [])
                self.assertIsNone(previous_response)
                return json.dumps(VALID_MODEL_RECORD)

            summary = core.run_removal_prompt_generation_batch(
                [job],
                infer_one=infer_one,
                output_dir=output_dir,
                runtime=core.RuntimeConfig("internvl-local-chat", "model", [0], 768),
                retries=0,
                overwrite_output=False,
            )

            canonical_records = core.read_jsonl(output_dir / core.CANONICAL_FILENAME)
            raw_records = core.read_jsonl(output_dir / core.RAW_FILENAME)

        self.assertEqual(summary.succeeded, 1)
        self.assertEqual(
            canonical_records[0]["edit_prompt"], VALID_MODEL_RECORD["edit_prompt"]
        )
        self.assertEqual(raw_records[0]["status"], "success")
        self.assertEqual(raw_records[0]["parsed_record"], canonical_records[0])

    def test_run_batch_writes_source_image_id_to_canonical_and_raw_audit(self) -> None:
        job = core.build_removal_prompt_jobs(
            source_records=[SOURCE_TOP_HAT_01],
            removal_records=[REMOVAL_RECORD_01],
            manifest_records=[MANIFEST_RECORDS_TRAIN[0]],
        )[0]

        with tempfile.TemporaryDirectory() as tmp_dir_str:
            output_dir = Path(tmp_dir_str)

            summary = core.run_removal_prompt_generation_batch(
                [job],
                infer_one=lambda prompt_job, validation_errors, previous_response: (
                    json.dumps(VALID_MODEL_RECORD)
                ),
                output_dir=output_dir,
                runtime=core.RuntimeConfig("internvl-local-chat", "model", [0], 768),
                retries=0,
                overwrite_output=False,
            )

            canonical_records = core.read_jsonl(output_dir / core.CANONICAL_FILENAME)
            raw_records = core.read_jsonl(output_dir / core.RAW_FILENAME)

        self.assertEqual(summary.succeeded, 1)
        self.assertEqual(
            canonical_records[0]["source_image_id"], "00187__top_hat_01s__aaaa1111"
        )
        self.assertEqual(
            raw_records[0]["source_image_id"], "00187__top_hat_01s__aaaa1111"
        )
        self.assertEqual(
            raw_records[0]["image_path"], "/data/images/00187_top_hat/top_hat_01s.jpg"
        )


if __name__ == "__main__":
    unittest.main()
