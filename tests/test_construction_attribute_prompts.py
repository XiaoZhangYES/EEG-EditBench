from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from construction.edit_prompts import attribute as core  # noqa: E402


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


ATTRIBUTE_RECORD = {
    "concept_id": "00008",
    "raw_concept": "basketball",
    "color": [
        {
            "target_attribute": "blue with white lines",
            "rationale": "Changing the color from orange to blue preserves basketball identity.",
        }
    ],
    "material_or_finish": [],
    "texture_or_pattern": [],
    "shape_or_size": [
        {
            "target_attribute": "noticeably larger",
            "rationale": "A modest size change preserves the basketball identity.",
        }
    ],
    "state_or_condition": [],
    "insufficient_attributes": [
        {"attribute_type": "material_or_finish", "reason": "empty"},
        {"attribute_type": "texture_or_pattern", "reason": "empty"},
        {"attribute_type": "state_or_condition", "reason": "empty"},
    ],
}


MANIFEST_RECORDS = [
    {
        "concept_id": "00008",
        "raw_concept": "basketball",
        "image_path": "/data/images/00008_basketball/basketball_05s.jpg",
    }
]


VALID_MODEL_RECORD = {
    "edit_prompt": (
        "The source image is the canvas. Edit only the basketball's color to blue with white lines. "
        "Keep the object identity as a basketball and preserve the wooden court background, camera angle, "
        "composition, object placement, lighting, shadows, and all non-target details."
    )
}


class AttributePromptJobTests(unittest.TestCase):
    def test_build_prompt_jobs_expands_attribute_targets(self) -> None:
        jobs = core.build_attribute_prompt_jobs(
            source_records=[SOURCE_BASKETBALL],
            attribute_records=[ATTRIBUTE_RECORD],
            manifest_records=MANIFEST_RECORDS,
        )

        self.assertEqual(len(jobs), 2)
        self.assertEqual(jobs[0]["concept_id"], "00008")
        self.assertEqual(
            jobs[0]["image_path"], "/data/images/00008_basketball/basketball_05s.jpg"
        )
        self.assertEqual(
            jobs[0]["target"],
            {"attribute_type": "color", "target_attribute": "blue with white lines"},
        )
        self.assertEqual(
            jobs[1]["target"],
            {
                "attribute_type": "shape_or_size",
                "target_attribute": "noticeably larger",
            },
        )
        self.assertEqual(
            jobs[0]["source_record"]["main_object_description"],
            SOURCE_BASKETBALL["main_object_description"],
        )

    def test_build_prompt_jobs_keeps_same_concept_source_images_separate(self) -> None:
        source_a = dict(
            SOURCE_BASKETBALL,
            source_image_id="00008__basketball_01s__aaaa1111",
            image_path="/tmp/things/basketball_01s.jpg",
        )
        source_b = dict(
            SOURCE_BASKETBALL,
            source_image_id="00008__basketball_02s__bbbb2222",
            image_path="/tmp/things/basketball_02s.jpg",
            main_object_description="A basketball sitting on an outdoor asphalt court.",
        )
        attribute_a = dict(
            ATTRIBUTE_RECORD,
            source_image_id="00008__basketball_01s__aaaa1111",
            image_path="/tmp/things/basketball_01s.jpg",
        )
        attribute_b = dict(
            ATTRIBUTE_RECORD,
            source_image_id="00008__basketball_02s__bbbb2222",
            image_path="/tmp/things/basketball_02s.jpg",
        )
        manifest = [
            {
                "source_image_id": "00008__basketball_01s__aaaa1111",
                "concept_id": "00008",
                "raw_concept": "basketball",
                "image_path": "/tmp/things/basketball_01s.jpg",
            },
            {
                "source_image_id": "00008__basketball_02s__bbbb2222",
                "concept_id": "00008",
                "raw_concept": "basketball",
                "image_path": "/tmp/things/basketball_02s.jpg",
            },
        ]

        jobs = core.build_attribute_prompt_jobs(
            source_records=[source_a, source_b],
            attribute_records=[attribute_a, attribute_b],
            manifest_records=manifest,
        )
        color_jobs = [job for job in jobs if job["target"]["attribute_type"] == "color"]

        self.assertEqual(
            [job["source_image_id"] for job in color_jobs],
            [
                "00008__basketball_01s__aaaa1111",
                "00008__basketball_02s__bbbb2222",
            ],
        )
        self.assertEqual(
            [job["image_path"] for job in color_jobs],
            [
                "/tmp/things/basketball_01s.jpg",
                "/tmp/things/basketball_02s.jpg",
            ],
        )
        self.assertEqual(
            color_jobs[1]["source_record"]["main_object_description"],
            "A basketball sitting on an outdoor asphalt court.",
        )

    def test_build_prompt_jobs_fails_when_source_context_is_missing(self) -> None:
        with self.assertRaisesRegex(
            core.AttributePromptGenerationError, "missing source-understanding record"
        ):
            core.build_attribute_prompt_jobs(
                source_records=[],
                attribute_records=[ATTRIBUTE_RECORD],
                manifest_records=MANIFEST_RECORDS,
            )

    def test_prepare_prompt_jobs_skips_existing_successes_and_applies_limit(
        self,
    ) -> None:
        jobs = core.build_attribute_prompt_jobs(
            source_records=[SOURCE_BASKETBALL],
            attribute_records=[ATTRIBUTE_RECORD],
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
                    "edit_type": "attribute",
                    "target": {
                        "attribute_type": "color",
                        "target_attribute": "blue with white lines",
                    },
                    "edit_prompt": "already generated",
                },
            )

            pending, skipped = core.prepare_prompt_jobs(
                jobs, canonical, force=False, limit=1
            )

        self.assertEqual(skipped, 1)
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["target"]["attribute_type"], "shape_or_size")

    def test_prepare_prompt_jobs_skips_completed_source_image_id_only(self) -> None:
        jobs = [
            {
                "source_image_id": "00008__basketball_01s__aaaa1111",
                "concept_id": "00008",
                "image_path": "/tmp/things/basketball_01s.jpg",
                "raw_concept": "basketball",
                "target": {
                    "attribute_type": "color",
                    "target_attribute": "blue with white lines",
                },
            },
            {
                "source_image_id": "00008__basketball_02s__bbbb2222",
                "concept_id": "00008",
                "image_path": "/tmp/things/basketball_02s.jpg",
                "raw_concept": "basketball",
                "target": {
                    "attribute_type": "color",
                    "target_attribute": "blue with white lines",
                },
            },
        ]
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            canonical = Path(tmp_dir_str) / core.CANONICAL_FILENAME
            core.append_jsonl(
                canonical,
                {
                    "source_image_id": "00008__basketball_01s__aaaa1111",
                    "concept_id": "00008",
                    "image_path": "/tmp/things/basketball_01s.jpg",
                    "raw_concept": "basketball",
                    "edit_type": "attribute",
                    "target": {
                        "attribute_type": "color",
                        "target_attribute": "blue with white lines",
                    },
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


class AttributePromptAndValidationTests(unittest.TestCase):
    def test_agent_prompt_contains_attribute_only_constraints(self) -> None:
        job = core.build_attribute_prompt_jobs(
            source_records=[SOURCE_BASKETBALL],
            attribute_records=[ATTRIBUTE_RECORD],
            manifest_records=MANIFEST_RECORDS,
        )[0]

        prompt = core.build_attribute_prompt_generation_prompt(job)

        self.assertIn("source image is the canvas", prompt)
        self.assertIn("Change only the main object's color", prompt)
        self.assertIn("blue with white lines", prompt)
        self.assertIn("Keep the object identity as basketball", prompt)
        self.assertIn("Do not replace the object", prompt)
        self.assertIn("Do not change the background or scene", prompt)
        self.assertIn("wooden basketball court", prompt)
        self.assertIn('"edit_prompt"', prompt)
        self.assertNotIn('"rationale"', prompt)

    def test_shape_size_prompt_contains_modest_geometry_constraint(self) -> None:
        job = core.build_attribute_prompt_jobs(
            source_records=[SOURCE_BASKETBALL],
            attribute_records=[ATTRIBUTE_RECORD],
            manifest_records=MANIFEST_RECORDS,
        )[1]

        prompt = core.build_attribute_prompt_generation_prompt(job)

        self.assertIn("For shape_or_size edits", prompt)
        self.assertIn("clearly visible geometry change", prompt)
        self.assertIn("preserving recognizability", prompt)

    def test_validate_model_record_returns_canonical_record(self) -> None:
        job = core.build_attribute_prompt_jobs(
            source_records=[SOURCE_BASKETBALL],
            attribute_records=[ATTRIBUTE_RECORD],
            manifest_records=MANIFEST_RECORDS,
        )[0]

        validated = core.validate_attribute_prompt_record(VALID_MODEL_RECORD, job)

        self.assertEqual(
            validated,
            {
                "concept_id": "00008",
                "image_path": "/data/images/00008_basketball/basketball_05s.jpg",
                "raw_concept": "basketball",
                "edit_type": "attribute",
                "target": {
                    "attribute_type": "color",
                    "target_attribute": "blue with white lines",
                },
                "edit_prompt": VALID_MODEL_RECORD["edit_prompt"],
            },
        )

    def test_validate_model_record_preserves_source_image_id_when_present(self) -> None:
        job = dict(
            core.build_attribute_prompt_jobs(
                source_records=[
                    dict(
                        SOURCE_BASKETBALL,
                        source_image_id="00008__basketball_01s__aaaa1111",
                    )
                ],
                attribute_records=[
                    dict(
                        ATTRIBUTE_RECORD,
                        source_image_id="00008__basketball_01s__aaaa1111",
                        image_path="/tmp/things/basketball_01s.jpg",
                    )
                ],
                manifest_records=[
                    {
                        "source_image_id": "00008__basketball_01s__aaaa1111",
                        "concept_id": "00008",
                        "raw_concept": "basketball",
                        "image_path": "/tmp/things/basketball_01s.jpg",
                    }
                ],
            )[0]
        )

        validated = core.validate_attribute_prompt_record(VALID_MODEL_RECORD, job)

        self.assertEqual(
            validated["source_image_id"], "00008__basketball_01s__aaaa1111"
        )
        self.assertEqual(validated["image_path"], "/tmp/things/basketball_01s.jpg")

    def test_validate_model_record_rejects_extra_fields(self) -> None:
        job = core.build_attribute_prompt_jobs(
            source_records=[SOURCE_BASKETBALL],
            attribute_records=[ATTRIBUTE_RECORD],
            manifest_records=MANIFEST_RECORDS,
        )[0]

        with self.assertRaisesRegex(
            core.AttributePromptGenerationValidationError, "schema keys"
        ):
            core.validate_attribute_prompt_record(
                {"edit_prompt": "x", "rationale": "extra"}, job
            )

    def test_parse_model_json_accepts_plain_and_fenced_json(self) -> None:
        self.assertEqual(
            core.parse_model_json(json.dumps(VALID_MODEL_RECORD)), VALID_MODEL_RECORD
        )
        fenced = "```json\n" + json.dumps(VALID_MODEL_RECORD) + "\n```"
        self.assertEqual(core.parse_model_json(fenced), VALID_MODEL_RECORD)


class AttributePromptBatchTests(unittest.TestCase):
    def test_run_attribute_prompt_generation_batch_writes_canonical_and_raw_success(
        self,
    ) -> None:
        job = core.build_attribute_prompt_jobs(
            source_records=[SOURCE_BASKETBALL],
            attribute_records=[ATTRIBUTE_RECORD],
            manifest_records=MANIFEST_RECORDS,
        )[0]

        with tempfile.TemporaryDirectory() as tmp_dir_str:
            output_dir = Path(tmp_dir_str)

            def infer_one(prompt_job, validation_errors, previous_response):
                self.assertEqual(
                    prompt_job["target"]["target_attribute"], "blue with white lines"
                )
                self.assertEqual(validation_errors, [])
                self.assertIsNone(previous_response)
                return json.dumps(VALID_MODEL_RECORD)

            summary = core.run_attribute_prompt_generation_batch(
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


if __name__ == "__main__":
    unittest.main()
