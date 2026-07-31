from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from construction import source_understanding as core  # noqa: E402


VALID_MANIFEST_RECORD = {
    "concept_id": "00040",
    "raw_concept": "chest2",
    "image_path": "/tmp/chest2_02s.jpg",
}

VALID_TRAIN_MANIFEST_RECORD = {
    "source_image_id": "00040__chest2_01s__aaaa1111",
    "concept_id": "00040",
    "raw_concept": "chest2",
    "image_path": "/tmp/chest2_01s.jpg",
}


VALID_MODEL_RECORD = {
    "concept_id": "00040",
    "raw_concept": "chest2",
    "main_object_description": "a large rectangular wooden storage trunk in the lower center foreground",
    "semantic_description": "a furniture object used as a storage container",
    "attribute_description": "dark wooden boards with metal reinforcements and a decorative front emblem",
    "spatial_description": "the object is large in the frame, viewed from the front at a slight angle, and unobstructed",
    "background_description": "an indoor room with stairs, a wall, floor, and soft lighting",
    "editability": {
        "semantic_replacement": {"status": "accept", "reason": None},
        "attribute_edit": {"status": "accept", "reason": None},
        "background_edit": {"status": "accept", "reason": None},
        "removal_edit": {"status": "accept", "reason": None},
    },
}


def clone_valid_model_record() -> dict:
    return json.loads(json.dumps(VALID_MODEL_RECORD))


class SourceUnderstandingPromptAndSchemaTests(unittest.TestCase):
    def test_prompt_uses_raw_concept_as_weak_hint_and_demands_exact_json(self) -> None:
        prompt = core.build_source_understanding_prompt("00040", "chest2")

        self.assertIn("concept_id: 00040", prompt)
        self.assertIn("raw_concept: chest2", prompt)
        self.assertIn("weak dataset label", prompt)
        self.assertIn("Return valid JSON only", prompt)
        self.assertIn("exactly these top-level schema keys", prompt)
        self.assertIn('"main_object_description"', prompt)
        self.assertIn('"semantic_description"', prompt)
        self.assertIn('"attribute_description"', prompt)
        self.assertIn('"spatial_description"', prompt)
        self.assertIn('"background_description"', prompt)
        self.assertIn('"editability"', prompt)
        self.assertIn('"semantic_replacement"', prompt)
        self.assertIn('"attribute_edit"', prompt)
        self.assertIn('"background_edit"', prompt)
        self.assertIn('"removal_edit"', prompt)
        deprecated_key = '"viewpoint' + '_edit"'
        self.assertNotIn(deprecated_key, prompt)
        self.assertIn("Do not output bounding boxes", prompt)
        self.assertIn("Do not include replacement suggestions", prompt)

    def test_parse_model_json_accepts_plain_json_and_fenced_json(self) -> None:
        self.assertEqual(
            core.parse_model_json(json.dumps(VALID_MODEL_RECORD)), VALID_MODEL_RECORD
        )

        fenced = "```json\n" + json.dumps(VALID_MODEL_RECORD) + "\n```"
        self.assertEqual(core.parse_model_json(fenced), VALID_MODEL_RECORD)

    def test_validate_source_record_accepts_exact_valid_record(self) -> None:
        validated = core.validate_source_record(
            VALID_MODEL_RECORD, VALID_MANIFEST_RECORD
        )
        self.assertEqual(validated, VALID_MODEL_RECORD)

    def test_validate_source_record_rejects_invalid_editability_status(self) -> None:
        record = clone_valid_model_record()
        record["editability"]["attribute_edit"]["status"] = "maybe"
        with self.assertRaisesRegex(
            core.SourceUnderstandingValidationError, "attribute_edit.status"
        ):
            core.validate_source_record(record, VALID_MANIFEST_RECORD)

    def test_validate_source_record_requires_accept_reasons_to_be_null(self) -> None:
        record = clone_valid_model_record()
        record["editability"]["semantic_replacement"]["reason"] = "clear object"
        with self.assertRaisesRegex(
            core.SourceUnderstandingValidationError, "semantic_replacement.reason"
        ):
            core.validate_source_record(record, VALID_MANIFEST_RECORD)

    def test_validate_source_record_requires_borderline_and_reject_reasons(
        self,
    ) -> None:
        record = clone_valid_model_record()
        record["editability"]["semantic_replacement"] = {
            "status": "borderline",
            "reason": None,
        }
        with self.assertRaisesRegex(
            core.SourceUnderstandingValidationError, "semantic_replacement.reason"
        ):
            core.validate_source_record(record, VALID_MANIFEST_RECORD)

        record = clone_valid_model_record()
        record["editability"]["removal_edit"] = {"status": "reject", "reason": ""}
        with self.assertRaisesRegex(
            core.SourceUnderstandingValidationError, "removal_edit.reason"
        ):
            core.validate_source_record(record, VALID_MANIFEST_RECORD)

    def test_validate_source_record_rejects_schema_mismatch_and_extra_fields(
        self,
    ) -> None:
        record = dict(VALID_MODEL_RECORD, extra="not allowed")
        with self.assertRaisesRegex(
            core.SourceUnderstandingValidationError, "schema keys"
        ):
            core.validate_source_record(record, VALID_MANIFEST_RECORD)

        wrong_id = dict(VALID_MODEL_RECORD, concept_id="99999")
        with self.assertRaisesRegex(
            core.SourceUnderstandingValidationError, "concept_id"
        ):
            core.validate_source_record(wrong_id, VALID_MANIFEST_RECORD)

    def test_validate_source_record_rejects_editability_schema_mismatch(self) -> None:
        record = clone_valid_model_record()
        del record["editability"]["removal_edit"]
        with self.assertRaisesRegex(
            core.SourceUnderstandingValidationError, "editability keys"
        ):
            core.validate_source_record(record, VALID_MANIFEST_RECORD)

        record = clone_valid_model_record()
        record["editability"]["semantic_replacement"]["extra"] = "not allowed"
        with self.assertRaisesRegex(
            core.SourceUnderstandingValidationError, "semantic_replacement keys"
        ):
            core.validate_source_record(record, VALID_MANIFEST_RECORD)

    def test_read_manifest_requires_runner_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            manifest = Path(tmp_dir_str) / "manifest.jsonl"
            manifest.write_text(
                json.dumps({"concept_id": "00001", "raw_concept": "aircraft_carrier"})
                + "\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(core.SourceUnderstandingError, "image_path"):
                core.read_manifest(manifest)

    def test_read_manifest_rejects_missing_required_manifest_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            manifest = Path(tmp_dir_str) / "missing_manifest.jsonl"

            with self.assertRaises(core.SourceUnderstandingError) as caught:
                core.read_manifest(manifest)

        self.assertIn(str(manifest), str(caught.exception))

    def test_read_manifest_returns_records_in_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            manifest = Path(tmp_dir_str) / "manifest.jsonl"
            manifest.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "concept_id": "00001",
                                "raw_concept": "aircraft_carrier",
                                "image_path": "/tmp/a.jpg",
                            }
                        ),
                        json.dumps(
                            {
                                "concept_id": "00002",
                                "raw_concept": "antelope",
                                "image_path": "/tmp/b.jpg",
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            records = core.read_manifest(manifest)

        self.assertEqual(
            [record["concept_id"] for record in records], ["00001", "00002"]
        )
        self.assertEqual(records[1]["raw_concept"], "antelope")

    def test_read_jsonl_returns_empty_list_for_missing_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            missing = Path(tmp_dir_str) / "missing.jsonl"

            records = core.read_jsonl(missing)

        self.assertEqual(records, [])

    def test_read_jsonl_skips_blank_lines_and_preserves_object_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            path = Path(tmp_dir_str) / "records.jsonl"
            path.write_text(
                "\n"
                + json.dumps({"concept_id": "00001", "raw_concept": "aircraft_carrier"})
                + "\n\n  \n"
                + json.dumps({"concept_id": "00002", "raw_concept": "antelope"})
                + "\n",
                encoding="utf-8",
            )

            records = core.read_jsonl(path)

        self.assertEqual(
            records,
            [
                {"concept_id": "00001", "raw_concept": "aircraft_carrier"},
                {"concept_id": "00002", "raw_concept": "antelope"},
            ],
        )

    def test_read_jsonl_reports_path_and_line_number_for_invalid_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            path = Path(tmp_dir_str) / "records.jsonl"
            path.write_text(
                '{"concept_id": "00001"}\n{"concept_id": \n', encoding="utf-8"
            )

            with self.assertRaises(core.SourceUnderstandingError) as caught:
                core.read_jsonl(path)

        message = str(caught.exception)
        self.assertIn(str(path), message)
        self.assertIn(":2:", message)

    def test_read_jsonl_reports_path_and_line_number_for_non_object_line(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            path = Path(tmp_dir_str) / "records.jsonl"
            path.write_text('{"concept_id": "00001"}\n["00002"]\n', encoding="utf-8")

            with self.assertRaises(core.SourceUnderstandingError) as caught:
                core.read_jsonl(path)

        message = str(caught.exception)
        self.assertIn(str(path), message)
        self.assertIn(":2:", message)

    def test_read_manifest_rejects_empty_or_non_string_required_fields(self) -> None:
        cases = [
            (
                "concept_id",
                {"concept_id": "", "raw_concept": "chime", "image_path": "/tmp/a.jpg"},
            ),
            (
                "raw_concept",
                {"concept_id": "00001", "raw_concept": 12, "image_path": "/tmp/a.jpg"},
            ),
            (
                "image_path",
                {"concept_id": "00001", "raw_concept": "chime", "image_path": ""},
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            for field, record in cases:
                with self.subTest(field=field):
                    manifest = Path(tmp_dir_str) / f"{field}.jsonl"
                    manifest.write_text(json.dumps(record) + "\n", encoding="utf-8")

                    with self.assertRaisesRegex(core.SourceUnderstandingError, field):
                        core.read_manifest(manifest)

    def test_read_successful_concept_ids_ignores_invalid_concept_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            canonical = Path(tmp_dir_str) / core.CANONICAL_FILENAME
            records = [
                {"concept_id": "00040", "raw_concept": "chest2"},
                {"raw_concept": "missing id"},
                {"concept_id": 42, "raw_concept": "non-string id"},
                {"concept_id": "", "raw_concept": "empty id"},
                {"concept_id": "   ", "raw_concept": "blank id"},
                {"concept_id": "00041", "raw_concept": "chime"},
            ]
            canonical.write_text(
                "\n".join(json.dumps(record) for record in records) + "\n",
                encoding="utf-8",
            )

            concept_ids = core.read_successful_concept_ids(canonical)

        self.assertEqual(concept_ids, {"00040", "00041"})

    def test_prepare_run_records_skips_existing_successes_and_applies_limit(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            output_dir = Path(tmp_dir_str)
            canonical = output_dir / core.CANONICAL_FILENAME
            core.append_jsonl(canonical, VALID_MODEL_RECORD)
            records = [
                dict(
                    VALID_MANIFEST_RECORD, concept_id="00040", image_path="/tmp/a.jpg"
                ),
                {
                    "concept_id": "00041",
                    "raw_concept": "chime",
                    "image_path": "/tmp/b.jpg",
                },
                {
                    "concept_id": "00042",
                    "raw_concept": "chopsticks",
                    "image_path": "/tmp/c.jpg",
                },
            ]

            pending, skipped = core.prepare_run_records(
                records, canonical, force=False, limit=1
            )

        self.assertEqual(skipped, 1)
        self.assertEqual([record["concept_id"] for record in pending], ["00041"])

    def test_prepare_run_records_skips_completed_image_id_without_skipping_same_concept_image(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            output_dir = Path(tmp_dir_str)
            canonical = output_dir / core.CANONICAL_FILENAME
            core.append_jsonl(
                canonical,
                dict(
                    VALID_MODEL_RECORD,
                    source_image_id="00040__chest2_01s__aaaa1111",
                    image_path="/tmp/chest2_01s.jpg",
                ),
            )
            records = [
                dict(
                    VALID_TRAIN_MANIFEST_RECORD,
                    source_image_id="00040__chest2_01s__aaaa1111",
                    image_path="/tmp/chest2_01s.jpg",
                ),
                dict(
                    VALID_TRAIN_MANIFEST_RECORD,
                    source_image_id="00040__chest2_02s__bbbb2222",
                    image_path="/tmp/chest2_02s.jpg",
                ),
            ]

            pending, skipped = core.prepare_run_records(
                records, canonical, force=False, limit=None
            )

        self.assertEqual(skipped, 1)
        self.assertEqual(
            [record["source_image_id"] for record in pending],
            ["00040__chest2_02s__bbbb2222"],
        )

    def test_prepare_run_records_counts_later_successes_before_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            output_dir = Path(tmp_dir_str)
            canonical = output_dir / core.CANONICAL_FILENAME
            core.append_jsonl(canonical, dict(VALID_MODEL_RECORD, concept_id="00043"))
            records = [
                {
                    "concept_id": "00041",
                    "raw_concept": "chime",
                    "image_path": "/tmp/a.jpg",
                },
                {
                    "concept_id": "00042",
                    "raw_concept": "chopsticks",
                    "image_path": "/tmp/b.jpg",
                },
                {
                    "concept_id": "00043",
                    "raw_concept": "cymbal",
                    "image_path": "/tmp/c.jpg",
                },
            ]

            pending, skipped = core.prepare_run_records(
                records, canonical, force=False, limit=1
            )

        self.assertEqual([record["concept_id"] for record in pending], ["00041"])
        self.assertEqual(skipped, 1)

    def test_prepare_run_records_rejects_negative_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            canonical = Path(tmp_dir_str) / core.CANONICAL_FILENAME
            records = [VALID_MANIFEST_RECORD]

            with self.assertRaisesRegex(core.SourceUnderstandingError, "limit"):
                core.prepare_run_records(records, canonical, force=False, limit=-1)

    def test_prepare_run_records_force_ignores_existing_successes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            output_dir = Path(tmp_dir_str)
            canonical = output_dir / core.CANONICAL_FILENAME
            core.append_jsonl(canonical, VALID_MODEL_RECORD)
            records = [
                dict(
                    VALID_MANIFEST_RECORD, concept_id="00040", image_path="/tmp/a.jpg"
                ),
                {
                    "concept_id": "00041",
                    "raw_concept": "chime",
                    "image_path": "/tmp/b.jpg",
                },
            ]

            pending, skipped = core.prepare_run_records(
                records, canonical, force=True, limit=None
            )

        self.assertEqual(skipped, 0)
        self.assertEqual(
            [record["concept_id"] for record in pending], ["00040", "00041"]
        )

    def test_append_jsonl_creates_parent_and_writes_one_json_object_per_line(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            path = Path(tmp_dir_str) / "nested" / "records.jsonl"
            core.append_jsonl(path, {"concept_id": "00001", "text": "café"})
            core.append_jsonl(path, {"concept_id": "00002", "text": "tea"})
            lines = path.read_text(encoding="utf-8").splitlines()

        self.assertEqual(len(lines), 2)
        self.assertEqual(json.loads(lines[0]), {"concept_id": "00001", "text": "café"})
        self.assertEqual(json.loads(lines[1]), {"concept_id": "00002", "text": "tea"})

    def test_run_batch_writes_canonical_success_and_raw_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            image_path = tmp_dir / "image.jpg"
            image_path.write_bytes(b"not decoded in unit tests")
            output_dir = tmp_dir / "source_understanding"
            runtime = core.RuntimeConfig(
                backend="internvl-local-chat",
                model="OpenGVLab/InternVL3_5-38B",
                gpus=[0, 1, 2, 3],
                max_new_tokens=512,
                max_tiles=8,
            )
            manifest_record = dict(VALID_MANIFEST_RECORD, image_path=str(image_path))

            summary = core.run_source_understanding_batch(
                [manifest_record],
                infer_one=lambda record: json.dumps(VALID_MODEL_RECORD),
                output_dir=output_dir,
                runtime=runtime,
                retries=2,
            )

            canonical_lines = (
                (output_dir / core.CANONICAL_FILENAME)
                .read_text(encoding="utf-8")
                .splitlines()
            )
            raw_lines = (
                (output_dir / core.RAW_FILENAME)
                .read_text(encoding="utf-8")
                .splitlines()
            )

        self.assertEqual(summary.succeeded, 1)
        self.assertEqual(summary.failed, 0)
        self.assertEqual(json.loads(canonical_lines[0]), VALID_MODEL_RECORD)
        raw = json.loads(raw_lines[0])
        self.assertEqual(raw["status"], "success")
        self.assertEqual(raw["attempt_count"], 1)
        self.assertEqual(raw["parsed_record"], VALID_MODEL_RECORD)
        self.assertEqual(raw["errors"], [])
        self.assertEqual(raw["runtime"]["backend"], "internvl-local-chat")
        self.assertEqual(raw["runtime"]["gpus"], [0, 1, 2, 3])
        self.assertIn("elapsed_seconds", raw["runtime"])

    def test_run_batch_preserves_image_level_train_ids_for_same_concept_images(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            first_image = tmp_dir / "chest2_01s.jpg"
            second_image = tmp_dir / "chest2_02s.jpg"
            first_image.write_bytes(b"not decoded in unit tests")
            second_image.write_bytes(b"not decoded in unit tests")
            output_dir = tmp_dir / "source_understanding"
            runtime = core.RuntimeConfig(
                backend="internvl-local-chat",
                model="OpenGVLab/InternVL3_5-38B",
                gpus=[0, 1, 2, 3],
                max_new_tokens=512,
                max_tiles=8,
            )
            manifest_records = [
                dict(
                    VALID_TRAIN_MANIFEST_RECORD,
                    source_image_id="00040__chest2_01s__aaaa1111",
                    image_path=str(first_image),
                ),
                dict(
                    VALID_TRAIN_MANIFEST_RECORD,
                    source_image_id="00040__chest2_02s__bbbb2222",
                    image_path=str(second_image),
                ),
            ]

            summary = core.run_source_understanding_batch(
                manifest_records,
                infer_one=lambda record: json.dumps(VALID_MODEL_RECORD),
                output_dir=output_dir,
                runtime=runtime,
                retries=0,
            )

            canonical_records = [
                json.loads(line)
                for line in (output_dir / core.CANONICAL_FILENAME)
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            raw_records = [
                json.loads(line)
                for line in (output_dir / core.RAW_FILENAME)
                .read_text(encoding="utf-8")
                .splitlines()
            ]

        self.assertEqual(summary.succeeded, 2)
        self.assertEqual(
            [record["source_image_id"] for record in canonical_records],
            ["00040__chest2_01s__aaaa1111", "00040__chest2_02s__bbbb2222"],
        )
        self.assertEqual(
            [record["image_path"] for record in canonical_records],
            [str(first_image), str(second_image)],
        )
        self.assertEqual(
            [record["concept_id"] for record in canonical_records], ["00040", "00040"]
        )
        self.assertEqual(
            [record["source_image_id"] for record in raw_records],
            ["00040__chest2_01s__aaaa1111", "00040__chest2_02s__bbbb2222"],
        )

    def test_run_batch_can_overwrite_existing_output_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            image_path = tmp_dir / "image.jpg"
            image_path.write_bytes(b"not decoded in unit tests")
            output_dir = tmp_dir / "source_understanding"
            output_dir.mkdir()
            core.append_jsonl(
                output_dir / core.CANONICAL_FILENAME, {"concept_id": "stale"}
            )
            core.append_jsonl(output_dir / core.RAW_FILENAME, {"concept_id": "stale"})
            runtime = core.RuntimeConfig(
                backend="internvl-local-chat",
                model="OpenGVLab/InternVL3_5-38B",
                gpus=[0, 1, 2, 3],
                max_new_tokens=512,
                max_tiles=8,
            )
            manifest_record = dict(VALID_MANIFEST_RECORD, image_path=str(image_path))

            summary = core.run_source_understanding_batch(
                [manifest_record],
                infer_one=lambda record: json.dumps(VALID_MODEL_RECORD),
                output_dir=output_dir,
                runtime=runtime,
                retries=2,
                overwrite_output=True,
            )

            canonical_lines = (
                (output_dir / core.CANONICAL_FILENAME)
                .read_text(encoding="utf-8")
                .splitlines()
            )
            raw_lines = (
                (output_dir / core.RAW_FILENAME)
                .read_text(encoding="utf-8")
                .splitlines()
            )

        self.assertEqual(summary.succeeded, 1)
        self.assertEqual(len(canonical_lines), 1)
        self.assertEqual(len(raw_lines), 1)
        self.assertEqual(json.loads(canonical_lines[0]), VALID_MODEL_RECORD)
        self.assertEqual(json.loads(raw_lines[0])["parsed_record"], VALID_MODEL_RECORD)

    def test_run_batch_retries_invalid_json_and_writes_only_raw_failure(self) -> None:
        calls = []

        def invalid_infer(record):
            calls.append(record["concept_id"])
            return "not json"

        with tempfile.TemporaryDirectory() as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            image_path = tmp_dir / "image.jpg"
            image_path.write_bytes(b"not decoded in unit tests")
            output_dir = tmp_dir / "source_understanding"
            runtime = core.RuntimeConfig(
                backend="internvl-local-chat",
                model="OpenGVLab/InternVL3_5-38B",
                gpus=[0, 1, 2, 3],
                max_new_tokens=512,
                max_tiles=8,
            )
            summary = core.run_source_understanding_batch(
                [dict(VALID_MANIFEST_RECORD, image_path=str(image_path))],
                infer_one=invalid_infer,
                output_dir=output_dir,
                runtime=runtime,
                retries=2,
            )
            canonical = output_dir / core.CANONICAL_FILENAME
            raw = json.loads(
                (output_dir / core.RAW_FILENAME)
                .read_text(encoding="utf-8")
                .splitlines()[0]
            )

        self.assertEqual(calls, ["00040", "00040", "00040"])
        self.assertEqual(summary.succeeded, 0)
        self.assertEqual(summary.failed, 1)
        self.assertFalse(canonical.exists())
        self.assertEqual(raw["status"], "failure")
        self.assertEqual(raw["attempt_count"], 3)
        self.assertEqual(raw["parsed_record"], None)
        self.assertEqual(len(raw["errors"]), 3)

    def test_run_batch_preserves_source_image_id_on_retry_and_precheck_failures(
        self,
    ) -> None:
        retry_calls = []

        def invalid_infer(record):
            retry_calls.append(record["source_image_id"])
            return "not json"

        with tempfile.TemporaryDirectory() as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            image_path = tmp_dir / "image.jpg"
            image_path.write_bytes(b"not decoded in unit tests")
            output_dir = tmp_dir / "source_understanding"
            runtime = core.RuntimeConfig(
                backend="internvl-local-chat",
                model="OpenGVLab/InternVL3_5-38B",
                gpus=[0, 1, 2, 3],
                max_new_tokens=512,
                max_tiles=8,
            )
            retry_record = dict(
                VALID_TRAIN_MANIFEST_RECORD,
                source_image_id="00040__chest2_01s__aaaa1111",
                image_path=str(image_path),
            )
            missing_image_record = dict(
                VALID_TRAIN_MANIFEST_RECORD,
                source_image_id="00040__chest2_missing__cccc3333",
                image_path=str(tmp_dir / "missing.jpg"),
            )

            summary = core.run_source_understanding_batch(
                [retry_record, missing_image_record],
                infer_one=invalid_infer,
                output_dir=output_dir,
                runtime=runtime,
                retries=1,
            )
            raw_records = [
                json.loads(line)
                for line in (output_dir / core.RAW_FILENAME)
                .read_text(encoding="utf-8")
                .splitlines()
            ]

        self.assertEqual(summary.succeeded, 0)
        self.assertEqual(summary.failed, 2)
        self.assertEqual(
            retry_calls, ["00040__chest2_01s__aaaa1111", "00040__chest2_01s__aaaa1111"]
        )
        self.assertEqual(
            [record["source_image_id"] for record in raw_records],
            ["00040__chest2_01s__aaaa1111", "00040__chest2_missing__cccc3333"],
        )
        self.assertEqual([record["attempt_count"] for record in raw_records], [2, 0])

    def test_run_batch_records_missing_image_as_raw_failure_without_inference(
        self,
    ) -> None:
        calls = []

        with tempfile.TemporaryDirectory() as tmp_dir_str:
            output_dir = Path(tmp_dir_str) / "source_understanding"
            runtime = core.RuntimeConfig(
                backend="internvl-local-chat",
                model="OpenGVLab/InternVL3_5-38B",
                gpus=[0, 1, 2, 3],
                max_new_tokens=512,
                max_tiles=8,
            )
            summary = core.run_source_understanding_batch(
                [
                    dict(
                        VALID_MANIFEST_RECORD,
                        image_path="/tmp/path/that/does/not/exist.jpg",
                    )
                ],
                infer_one=lambda record: (
                    calls.append(record["concept_id"]) or json.dumps(VALID_MODEL_RECORD)
                ),
                output_dir=output_dir,
                runtime=runtime,
                retries=2,
            )
            raw = json.loads(
                (output_dir / core.RAW_FILENAME)
                .read_text(encoding="utf-8")
                .splitlines()[0]
            )

        self.assertEqual(calls, [])
        self.assertEqual(summary.succeeded, 0)
        self.assertEqual(summary.failed, 1)
        self.assertEqual(raw["status"], "failure")
        self.assertEqual(raw["attempt_count"], 0)
        self.assertIn("image_path is not readable", raw["errors"][0])

    def test_run_batch_can_use_preprocessing_pipeline_without_reordering_outputs(
        self,
    ) -> None:
        preprocess_calls = []
        infer_calls = []

        with tempfile.TemporaryDirectory() as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            first_image = tmp_dir / "first.jpg"
            second_image = tmp_dir / "second.jpg"
            first_image.write_bytes(b"not decoded in unit tests")
            second_image.write_bytes(b"not decoded in unit tests")
            output_dir = tmp_dir / "source_understanding"
            records = [
                dict(
                    VALID_TRAIN_MANIFEST_RECORD,
                    source_image_id="00040__chest2_01s__aaaa1111",
                    image_path=str(first_image),
                ),
                dict(
                    VALID_TRAIN_MANIFEST_RECORD,
                    source_image_id="00040__chest2_02s__bbbb2222",
                    image_path=str(second_image),
                ),
            ]

            def preprocess_one(record):
                preprocess_calls.append(record["source_image_id"])
                return f"prepared:{record['source_image_id']}"

            def infer_preprocessed(record, prepared):
                infer_calls.append((record["source_image_id"], prepared))
                return json.dumps(VALID_MODEL_RECORD)

            summary = core.run_source_understanding_batch(
                records,
                infer_one=lambda record: self.fail(
                    "legacy infer_one should not be used"
                ),
                preprocess_one=preprocess_one,
                infer_preprocessed=infer_preprocessed,
                preprocess_workers=2,
                preprocess_queue_depth=2,
                output_dir=output_dir,
                runtime=core.RuntimeConfig("internvl-local-chat", "model", [0], 512, 8),
                retries=0,
            )

            canonical_records = core.read_jsonl(output_dir / core.CANONICAL_FILENAME)

        self.assertEqual(summary.succeeded, 2)
        self.assertEqual(
            preprocess_calls,
            ["00040__chest2_01s__aaaa1111", "00040__chest2_02s__bbbb2222"],
        )
        self.assertEqual(
            infer_calls,
            [
                (
                    "00040__chest2_01s__aaaa1111",
                    "prepared:00040__chest2_01s__aaaa1111",
                ),
                (
                    "00040__chest2_02s__bbbb2222",
                    "prepared:00040__chest2_02s__bbbb2222",
                ),
            ],
        )
        self.assertEqual(
            [record["source_image_id"] for record in canonical_records],
            ["00040__chest2_01s__aaaa1111", "00040__chest2_02s__bbbb2222"],
        )

    def test_run_batch_records_preprocessing_failure_without_model_inference(
        self,
    ) -> None:
        infer_calls = []

        with tempfile.TemporaryDirectory() as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            image_path = tmp_dir / "image.jpg"
            image_path.write_bytes(b"not decoded in unit tests")
            output_dir = tmp_dir / "source_understanding"

            def preprocess_one(record):
                raise RuntimeError("preprocess failed")

            summary = core.run_source_understanding_batch(
                [dict(VALID_MANIFEST_RECORD, image_path=str(image_path))],
                infer_one=lambda record: self.fail(
                    "legacy infer_one should not be used"
                ),
                preprocess_one=preprocess_one,
                infer_preprocessed=lambda record, prepared: (
                    infer_calls.append(record) or json.dumps(VALID_MODEL_RECORD)
                ),
                preprocess_workers=1,
                preprocess_queue_depth=1,
                output_dir=output_dir,
                runtime=core.RuntimeConfig("internvl-local-chat", "model", [0], 512, 8),
                retries=1,
            )
            raw = core.read_jsonl(output_dir / core.RAW_FILENAME)[0]

        self.assertEqual(summary.failed, 1)
        self.assertEqual(infer_calls, [])
        self.assertEqual(raw["status"], "failure")
        self.assertEqual(raw["attempt_count"], 0)
        self.assertIn("preprocess failed", raw["errors"][0])

    def test_run_batch_rejects_invalid_preprocessing_arguments(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            with self.assertRaisesRegex(
                core.SourceUnderstandingError, "preprocess_workers"
            ):
                core.run_source_understanding_batch(
                    [],
                    infer_one=lambda record: "unused",
                    output_dir=Path(tmp_dir_str),
                    runtime=core.RuntimeConfig(
                        "internvl-local-chat", "model", [0], 512, 8
                    ),
                    retries=0,
                    preprocess_workers=-1,
                )

            with self.assertRaisesRegex(
                core.SourceUnderstandingError, "preprocess_one"
            ):
                core.run_source_understanding_batch(
                    [],
                    infer_one=lambda record: "unused",
                    output_dir=Path(tmp_dir_str),
                    runtime=core.RuntimeConfig(
                        "internvl-local-chat", "model", [0], 512, 8
                    ),
                    retries=0,
                    preprocess_workers=1,
                )
