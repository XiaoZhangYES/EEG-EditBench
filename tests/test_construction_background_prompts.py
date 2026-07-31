from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from construction.edit_prompts import background as core  # noqa: E402


SOURCE_BASKETBALL = {
    "concept_id": "00008",
    "raw_concept": "basketball",
    "main_object_description": "A basketball resting on a wooden court surface.",
    "semantic_description": "A sports ball used in the game of basketball.",
    "attribute_description": "The basketball is orange with black lines, showing a textured surface.",
    "spatial_description": "The basketball is positioned near a white line on the court, occupying the foreground.",
    "background_description": "The background consists of a wooden basketball court with visible lines.",
    "editability": {
        "semantic_replacement": {"status": "accept", "reason": None},
        "attribute_edit": {"status": "accept", "reason": None},
        "background_edit": {"status": "accept", "reason": None},
        "removal_edit": {"status": "accept", "reason": None},
    },
}


BACKGROUND_RECORD = {
    "concept_id": "00008",
    "raw_concept": "basketball",
    "background_scene_edits": [
        {
            "target_scene": "gymnasium with spectators",
            "rationale": "The new background is distinct from a wooden court while remaining sports-related.",
        }
    ],
    "insufficient": {"reason": None},
}


MANIFEST_RECORDS = [
    {
        "concept_id": "00008",
        "raw_concept": "basketball",
        "image_path": "/data/images/00008_basketball/basketball_05s.jpg",
    }
]

SOURCE_BASKETBALL_TRAIN_A = {
    **SOURCE_BASKETBALL,
    "source_image_id": "00008__basketball_01s__aaaa1111",
    "background_description": "The basketball is on a school gym floor.",
}

SOURCE_BASKETBALL_TRAIN_B = {
    **SOURCE_BASKETBALL,
    "source_image_id": "00008__basketball_02s__bbbb2222",
    "background_description": "The basketball is on an outdoor asphalt court.",
}

BACKGROUND_TRAIN_A = {
    **BACKGROUND_RECORD,
    "source_image_id": "00008__basketball_01s__aaaa1111",
    "image_path": "/tmp/train/basketball_01s.jpg",
    "background_scene_edits": [
        {
            "target_scene": "sports arena tunnel",
            "rationale": "The new background is distinct while remaining plausible for a basketball.",
        }
    ],
}

BACKGROUND_TRAIN_B = {
    **BACKGROUND_RECORD,
    "source_image_id": "00008__basketball_02s__bbbb2222",
    "image_path": "/tmp/train/basketball_02s.jpg",
    "background_scene_edits": [
        {
            "target_scene": "outdoor playground",
            "rationale": "The new background is distinct while remaining plausible for a basketball.",
        }
    ],
}

MANIFEST_TRAIN_RECORDS = [
    {
        "concept_id": "00008",
        "raw_concept": "basketball",
        "source_image_id": "00008__basketball_01s__aaaa1111",
        "image_path": "/tmp/train/basketball_01s.jpg",
    },
    {
        "concept_id": "00008",
        "raw_concept": "basketball",
        "source_image_id": "00008__basketball_02s__bbbb2222",
        "image_path": "/tmp/train/basketball_02s.jpg",
    },
]


VALID_MODEL_RECORD = {
    "edit_prompt": (
        "The source image is the canvas. Edit only the background scene to a gymnasium with spectators. "
        "Keep the basketball exactly unchanged, including its orange color, black lines, position, scale, "
        "viewpoint, lighting, and foreground composition."
    )
}


class BackgroundPromptJobTests(unittest.TestCase):
    def test_build_prompt_jobs_expands_background_targets(self) -> None:
        jobs = core.build_background_prompt_jobs(
            source_records=[SOURCE_BASKETBALL],
            background_records=[BACKGROUND_RECORD],
            manifest_records=MANIFEST_RECORDS,
        )

        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0]["concept_id"], "00008")
        self.assertEqual(
            jobs[0]["image_path"], "/data/images/00008_basketball/basketball_05s.jpg"
        )
        self.assertEqual(
            jobs[0]["target"], {"target_scene": "gymnasium with spectators"}
        )
        self.assertEqual(
            jobs[0]["source_record"]["attribute_description"],
            SOURCE_BASKETBALL["attribute_description"],
        )

    def test_build_prompt_jobs_uses_source_image_id_for_same_concept_train_records(
        self,
    ) -> None:
        jobs = core.build_background_prompt_jobs(
            source_records=[SOURCE_BASKETBALL_TRAIN_A, SOURCE_BASKETBALL_TRAIN_B],
            background_records=[BACKGROUND_TRAIN_A, BACKGROUND_TRAIN_B],
            manifest_records=MANIFEST_TRAIN_RECORDS,
        )

        self.assertEqual(len(jobs), 2)
        self.assertEqual(
            [job["source_image_id"] for job in jobs],
            [
                "00008__basketball_01s__aaaa1111",
                "00008__basketball_02s__bbbb2222",
            ],
        )
        self.assertEqual(
            [job["image_path"] for job in jobs],
            [
                "/tmp/train/basketball_01s.jpg",
                "/tmp/train/basketball_02s.jpg",
            ],
        )
        self.assertEqual(
            jobs[0]["source_record"]["background_description"],
            "The basketball is on a school gym floor.",
        )
        self.assertEqual(
            jobs[1]["source_record"]["background_description"],
            "The basketball is on an outdoor asphalt court.",
        )

    def test_build_prompt_jobs_rejects_ambiguous_same_concept_without_source_image_id(
        self,
    ) -> None:
        background_record = dict(BACKGROUND_RECORD)

        with self.assertRaisesRegex(
            core.BackgroundPromptGenerationError,
            "ambiguous source concept_id: 00008; use source_image_id",
        ):
            core.build_background_prompt_jobs(
                source_records=[SOURCE_BASKETBALL_TRAIN_A, SOURCE_BASKETBALL_TRAIN_B],
                background_records=[background_record],
                manifest_records=MANIFEST_TRAIN_RECORDS,
            )

    def test_build_prompt_jobs_skips_empty_background_edits(self) -> None:
        record = {
            "concept_id": "00008",
            "raw_concept": "basketball",
            "background_scene_edits": [],
            "insufficient": {"reason": "No reliable target scene."},
        }

        jobs = core.build_background_prompt_jobs(
            source_records=[SOURCE_BASKETBALL],
            background_records=[record],
            manifest_records=MANIFEST_RECORDS,
        )

        self.assertEqual(jobs, [])

    def test_prepare_prompt_jobs_skips_existing_successes(self) -> None:
        jobs = core.build_background_prompt_jobs(
            source_records=[SOURCE_BASKETBALL],
            background_records=[BACKGROUND_RECORD],
            manifest_records=MANIFEST_RECORDS,
        )
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            canonical = Path(tmp_dir_str) / core.CANONICAL_FILENAME
            core.append_jsonl(
                canonical,
                {
                    "concept_id": "00008",
                    "image_path": "/data/images/00008_basketball/basketball_05s.jpg",
                    "raw_concept": "basketball",
                    "edit_type": "background",
                    "target": {"target_scene": "gymnasium with spectators"},
                    "edit_prompt": "already generated",
                },
            )

            pending, skipped = core.prepare_prompt_jobs(
                jobs, canonical, force=False, limit=None
            )

        self.assertEqual(skipped, 1)
        self.assertEqual(pending, [])

    def test_prepare_prompt_jobs_uses_source_image_id_to_avoid_same_concept_resume_collisions(
        self,
    ) -> None:
        jobs = core.build_background_prompt_jobs(
            source_records=[SOURCE_BASKETBALL_TRAIN_A, SOURCE_BASKETBALL_TRAIN_B],
            background_records=[BACKGROUND_TRAIN_A, BACKGROUND_TRAIN_B],
            manifest_records=MANIFEST_TRAIN_RECORDS,
        )
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            canonical = Path(tmp_dir_str) / core.CANONICAL_FILENAME
            core.append_jsonl(
                canonical,
                {
                    "concept_id": "00008",
                    "source_image_id": "00008__basketball_01s__aaaa1111",
                    "image_path": "/tmp/train/basketball_01s.jpg",
                    "raw_concept": "basketball",
                    "edit_type": "background",
                    "target": {"target_scene": "sports arena tunnel"},
                    "edit_prompt": "already generated",
                },
            )

            pending, skipped = core.prepare_prompt_jobs(
                jobs, canonical, force=False, limit=None
            )

        self.assertEqual(skipped, 1)
        self.assertEqual(
            [job["source_image_id"] for job in pending],
            ["00008__basketball_02s__bbbb2222"],
        )


class BackgroundPromptAndValidationTests(unittest.TestCase):
    def test_agent_prompt_contains_background_only_constraints(self) -> None:
        job = core.build_background_prompt_jobs(
            source_records=[SOURCE_BASKETBALL],
            background_records=[BACKGROUND_RECORD],
            manifest_records=MANIFEST_RECORDS,
        )[0]

        prompt = core.build_background_prompt_generation_prompt(job)

        self.assertIn("source image is the canvas", prompt)
        self.assertIn("Edit only the background scene", prompt)
        self.assertIn("gymnasium with spectators", prompt)
        self.assertIn("Keep the main object exactly unchanged", prompt)
        self.assertIn(
            "Do not replace, recolor, reshape, move, resize, duplicate, remove, or occlude the main object",
            prompt,
        )
        self.assertIn(
            "Do not add new foreground objects that compete with the main object",
            prompt,
        )
        self.assertIn("orange with black lines", prompt)
        self.assertIn('"edit_prompt"', prompt)
        self.assertNotIn('"rationale"', prompt)

    def test_agent_prompt_includes_train_source_image_id_in_source_context(
        self,
    ) -> None:
        job = core.build_background_prompt_jobs(
            source_records=[SOURCE_BASKETBALL_TRAIN_A],
            background_records=[BACKGROUND_TRAIN_A],
            manifest_records=MANIFEST_TRAIN_RECORDS[:1],
        )[0]

        prompt = core.build_background_prompt_generation_prompt(job)

        self.assertIn('"source_image_id": "00008__basketball_01s__aaaa1111"', prompt)
        self.assertIn('"image_path": "/tmp/train/basketball_01s.jpg"', prompt)

    def test_validate_model_record_returns_canonical_record(self) -> None:
        job = core.build_background_prompt_jobs(
            source_records=[SOURCE_BASKETBALL],
            background_records=[BACKGROUND_RECORD],
            manifest_records=MANIFEST_RECORDS,
        )[0]

        validated = core.validate_background_prompt_record(VALID_MODEL_RECORD, job)

        self.assertEqual(
            validated,
            {
                "concept_id": "00008",
                "image_path": "/data/images/00008_basketball/basketball_05s.jpg",
                "raw_concept": "basketball",
                "edit_type": "background",
                "target": {"target_scene": "gymnasium with spectators"},
                "edit_prompt": VALID_MODEL_RECORD["edit_prompt"],
            },
        )

    def test_validate_model_record_preserves_train_source_image_id(self) -> None:
        job = core.build_background_prompt_jobs(
            source_records=[SOURCE_BASKETBALL_TRAIN_A],
            background_records=[BACKGROUND_TRAIN_A],
            manifest_records=MANIFEST_TRAIN_RECORDS[:1],
        )[0]

        validated = core.validate_background_prompt_record(VALID_MODEL_RECORD, job)

        self.assertEqual(
            validated["source_image_id"], "00008__basketball_01s__aaaa1111"
        )
        self.assertEqual(validated["image_path"], "/tmp/train/basketball_01s.jpg")

    def test_validate_model_record_rejects_extra_fields(self) -> None:
        job = core.build_background_prompt_jobs(
            source_records=[SOURCE_BASKETBALL],
            background_records=[BACKGROUND_RECORD],
            manifest_records=MANIFEST_RECORDS,
        )[0]

        with self.assertRaisesRegex(
            core.BackgroundPromptGenerationValidationError, "schema keys"
        ):
            core.validate_background_prompt_record(
                {"edit_prompt": "x", "rationale": "extra"}, job
            )

    def test_parse_model_json_accepts_plain_and_fenced_json(self) -> None:
        self.assertEqual(
            core.parse_model_json(json.dumps(VALID_MODEL_RECORD)), VALID_MODEL_RECORD
        )
        fenced = "```json\n" + json.dumps(VALID_MODEL_RECORD) + "\n```"
        self.assertEqual(core.parse_model_json(fenced), VALID_MODEL_RECORD)


class BackgroundPromptBatchTests(unittest.TestCase):
    def test_run_background_prompt_generation_batch_writes_canonical_and_raw_success(
        self,
    ) -> None:
        job = core.build_background_prompt_jobs(
            source_records=[SOURCE_BASKETBALL],
            background_records=[BACKGROUND_RECORD],
            manifest_records=MANIFEST_RECORDS,
        )[0]

        with tempfile.TemporaryDirectory() as tmp_dir_str:
            output_dir = Path(tmp_dir_str)

            def infer_one(prompt_job, validation_errors, previous_response):
                self.assertEqual(
                    prompt_job["target"]["target_scene"], "gymnasium with spectators"
                )
                self.assertEqual(validation_errors, [])
                self.assertIsNone(previous_response)
                return json.dumps(VALID_MODEL_RECORD)

            summary = core.run_background_prompt_generation_batch(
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

    def test_run_background_prompt_generation_batch_writes_train_source_identity_to_canonical_and_raw(
        self,
    ) -> None:
        job = core.build_background_prompt_jobs(
            source_records=[SOURCE_BASKETBALL_TRAIN_A],
            background_records=[BACKGROUND_TRAIN_A],
            manifest_records=MANIFEST_TRAIN_RECORDS[:1],
        )[0]

        with tempfile.TemporaryDirectory() as tmp_dir_str:
            output_dir = Path(tmp_dir_str)

            summary = core.run_background_prompt_generation_batch(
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
            canonical_records[0]["source_image_id"], "00008__basketball_01s__aaaa1111"
        )
        self.assertEqual(
            raw_records[0]["source_image_id"], "00008__basketball_01s__aaaa1111"
        )
        self.assertEqual(raw_records[0]["image_path"], "/tmp/train/basketball_01s.jpg")


if __name__ == "__main__":
    unittest.main()
