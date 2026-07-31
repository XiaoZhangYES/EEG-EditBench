from __future__ import annotations

import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]

from construction import image_editing as runner  # noqa: E402


SOURCE_IMAGE = "/dataset/test_images/00001_aircraft_carrier/aircraft_carrier_06s.jpg"


ATTRIBUTE_RECORD = {
    "concept_id": "00001",
    "image_path": SOURCE_IMAGE,
    "raw_concept": "aircraft_carrier",
    "edit_type": "attribute",
    "target": {"attribute_type": "color", "target_attribute": "blue"},
    "edit_prompt": "Change the aircraft carrier to blue.",
}

ATTRIBUTE_TRAIN_RECORD = {
    **ATTRIBUTE_RECORD,
    "source_image_id": "00001__aircraft_carrier_01s__aaaa1111",
    "image_path": "/tmp/fixtures/00001_aircraft_carrier/aircraft_carrier_01s.jpg",
}


REPLACEMENT_RECORD = {
    "schema_version": "replacement_prompt_source_only",
    "concept_id": "00001",
    "image_path": SOURCE_IMAGE,
    "raw_concept": "aircraft_carrier",
    "edit_type": "replacement",
    "conditioning_mode": "source-only",
    "target": {"distance_level": "near", "target_concept": "cruise ship"},
    "edit_prompt": "Replace the aircraft carrier with a cruise ship.",
}

REPLACEMENT_TRAIN_RECORD = {
    **REPLACEMENT_RECORD,
    "source_image_id": "00001__aircraft_carrier_01s__aaaa1111",
    "image_path": "/tmp/fixtures/00001_aircraft_carrier/aircraft_carrier_01s.jpg",
}


BACKGROUND_RECORD = {
    "concept_id": "00001",
    "image_path": SOURCE_IMAGE,
    "raw_concept": "aircraft_carrier",
    "edit_type": "background",
    "target": {"target_scene": "harbor dock"},
    "edit_prompt": "Change the background to a harbor dock.",
}

BACKGROUND_TRAIN_RECORD = {
    **BACKGROUND_RECORD,
    "source_image_id": "00001__aircraft_carrier_01s__aaaa1111",
    "image_path": "/tmp/fixtures/00001_aircraft_carrier/aircraft_carrier_01s.jpg",
}


REMOVAL_RECORD = {
    "concept_id": "00001",
    "image_path": SOURCE_IMAGE,
    "raw_concept": "aircraft_carrier",
    "edit_type": "removal",
    "target": {
        "removal_target": "A large gray naval ship with a flat deck",
        "fill_strategy": "Reconstruct the calm ocean.",
    },
    "edit_prompt": "Remove the aircraft carrier.",
}

REMOVAL_TRAIN_RECORD = {
    **REMOVAL_RECORD,
    "source_image_id": "00001__aircraft_carrier_01s__aaaa1111",
    "image_path": "/tmp/fixtures/00001_aircraft_carrier/aircraft_carrier_01s.jpg",
}


def write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )


class ObjectEditDatasetGeneratorTests(unittest.TestCase):
    def test_build_dataset_paths_preserves_source_parent_and_filename(self) -> None:
        dataset_root = Path("/tmp/object_edit_dataset")
        record = runner.validate_prompt_record(REPLACEMENT_RECORD, "replacement")

        paths = runner.build_dataset_paths(record, dataset_root=dataset_root)

        self.assertEqual(paths.concept_dir, dataset_root / "00001_aircraft_carrier")
        self.assertEqual(
            paths.source_copy_path,
            dataset_root / "00001_aircraft_carrier" / "aircraft_carrier_06s.jpg",
        )
        self.assertEqual(
            paths.output_path,
            dataset_root
            / "00001_aircraft_carrier"
            / "replacement"
            / "aircraft_carrier_06s__near_cruise_ship.png",
        )

    def test_edit_descriptors_are_derived_from_target_fields(self) -> None:
        cases = [
            (ATTRIBUTE_RECORD, "attribute", "color_blue"),
            (REPLACEMENT_RECORD, "replacement", "near_cruise_ship"),
            (BACKGROUND_RECORD, "background", "harbor_dock"),
            (REMOVAL_RECORD, "removal", "remove_main_object"),
        ]

        for raw_record, edit_type, expected in cases:
            with self.subTest(edit_type=edit_type):
                record = runner.validate_prompt_record(raw_record, edit_type)

                self.assertEqual(runner.edit_descriptor(record), expected)

    def test_validate_prompt_record_preserves_source_image_id_when_present(
        self,
    ) -> None:
        record = runner.validate_prompt_record(ATTRIBUTE_TRAIN_RECORD, "attribute")

        self.assertEqual(
            record["source_image_id"], "00001__aircraft_carrier_01s__aaaa1111"
        )
        self.assertEqual(
            record["image_path"],
            "/tmp/fixtures/00001_aircraft_carrier/aircraft_carrier_01s.jpg",
        )

        replacement = runner.validate_prompt_record(
            REPLACEMENT_TRAIN_RECORD, "replacement"
        )
        self.assertEqual(
            replacement["source_image_id"], "00001__aircraft_carrier_01s__aaaa1111"
        )
        self.assertEqual(
            replacement["image_path"],
            "/tmp/fixtures/00001_aircraft_carrier/aircraft_carrier_01s.jpg",
        )

        background = runner.validate_prompt_record(
            BACKGROUND_TRAIN_RECORD, "background"
        )
        self.assertEqual(
            background["source_image_id"], "00001__aircraft_carrier_01s__aaaa1111"
        )
        self.assertEqual(
            background["image_path"],
            "/tmp/fixtures/00001_aircraft_carrier/aircraft_carrier_01s.jpg",
        )

        removal = runner.validate_prompt_record(REMOVAL_TRAIN_RECORD, "removal")
        self.assertEqual(
            removal["source_image_id"], "00001__aircraft_carrier_01s__aaaa1111"
        )
        self.assertEqual(
            removal["image_path"],
            "/tmp/fixtures/00001_aircraft_carrier/aircraft_carrier_01s.jpg",
        )

    def test_attribute_train_output_paths_include_source_image_id(self) -> None:
        dataset_root = Path("/tmp/object_edit_dataset")
        record_a = runner.validate_prompt_record(ATTRIBUTE_TRAIN_RECORD, "attribute")
        record_b = runner.validate_prompt_record(
            {
                **ATTRIBUTE_TRAIN_RECORD,
                "source_image_id": "00001__aircraft_carrier_02s__bbbb2222",
                "image_path": "/tmp/fixtures/00001_aircraft_carrier/aircraft_carrier_02s.jpg",
            },
            "attribute",
        )

        path_a = runner.build_dataset_paths(
            record_a, dataset_root=dataset_root
        ).output_path
        path_b = runner.build_dataset_paths(
            record_b, dataset_root=dataset_root
        ).output_path

        self.assertNotEqual(path_a, path_b)
        self.assertIn("00001_aircraft_carrier_01s_aaaa1111", path_a.name)
        self.assertIn("00001_aircraft_carrier_02s_bbbb2222", path_b.name)

    def test_replacement_train_output_paths_include_source_image_id(self) -> None:
        dataset_root = Path("/tmp/object_edit_dataset")
        record_a = runner.validate_prompt_record(
            REPLACEMENT_TRAIN_RECORD, "replacement"
        )
        record_b = runner.validate_prompt_record(
            {
                **REPLACEMENT_TRAIN_RECORD,
                "source_image_id": "00001__aircraft_carrier_02s__bbbb2222",
                "image_path": "/tmp/fixtures/00001_aircraft_carrier/aircraft_carrier_02s.jpg",
            },
            "replacement",
        )

        path_a = runner.build_dataset_paths(
            record_a, dataset_root=dataset_root
        ).output_path
        path_b = runner.build_dataset_paths(
            record_b, dataset_root=dataset_root
        ).output_path

        self.assertNotEqual(path_a, path_b)
        self.assertIn("00001_aircraft_carrier_01s_aaaa1111", path_a.name)
        self.assertIn("00001_aircraft_carrier_02s_bbbb2222", path_b.name)

    def test_background_train_output_paths_include_source_image_id(self) -> None:
        dataset_root = Path("/tmp/object_edit_dataset")
        record_a = runner.validate_prompt_record(BACKGROUND_TRAIN_RECORD, "background")
        record_b = runner.validate_prompt_record(
            {
                **BACKGROUND_TRAIN_RECORD,
                "source_image_id": "00001__aircraft_carrier_02s__bbbb2222",
                "image_path": "/tmp/fixtures/00001_aircraft_carrier/aircraft_carrier_02s.jpg",
            },
            "background",
        )

        path_a = runner.build_dataset_paths(
            record_a, dataset_root=dataset_root
        ).output_path
        path_b = runner.build_dataset_paths(
            record_b, dataset_root=dataset_root
        ).output_path

        self.assertNotEqual(path_a, path_b)
        self.assertIn("00001_aircraft_carrier_01s_aaaa1111", path_a.name)
        self.assertIn("00001_aircraft_carrier_02s_bbbb2222", path_b.name)

    def test_removal_train_output_paths_include_source_image_id(self) -> None:
        dataset_root = Path("/tmp/object_edit_dataset")
        record_a = runner.validate_prompt_record(REMOVAL_TRAIN_RECORD, "removal")
        record_b = runner.validate_prompt_record(
            {
                **REMOVAL_TRAIN_RECORD,
                "source_image_id": "00001__aircraft_carrier_02s__bbbb2222",
                "image_path": "/tmp/fixtures/00001_aircraft_carrier/aircraft_carrier_02s.jpg",
            },
            "removal",
        )

        path_a = runner.build_dataset_paths(
            record_a, dataset_root=dataset_root
        ).output_path
        path_b = runner.build_dataset_paths(
            record_b, dataset_root=dataset_root
        ).output_path

        self.assertNotEqual(path_a, path_b)
        self.assertIn("00001_aircraft_carrier_01s_aaaa1111", path_a.name)
        self.assertIn("00001_aircraft_carrier_02s_bbbb2222", path_b.name)

    def test_attribute_train_result_records_include_source_image_id(self) -> None:
        record = runner.validate_prompt_record(ATTRIBUTE_TRAIN_RECORD, "attribute")
        args = Namespace(seed=0, steps=4, guidance_scale=1.0)

        result = runner.result_record(
            record,
            status="success",
            output_path=Path("/tmp/out.png"),
            error=None,
            elapsed_seconds=1.23456,
            args=args,
        )

        self.assertEqual(
            result["source_image_id"], "00001__aircraft_carrier_01s__aaaa1111"
        )

    def test_replacement_train_result_records_include_source_image_id(self) -> None:
        record = runner.validate_prompt_record(REPLACEMENT_TRAIN_RECORD, "replacement")
        args = Namespace(seed=0, steps=4, guidance_scale=1.0)

        result = runner.result_record(
            record,
            status="success",
            output_path=Path("/tmp/out.png"),
            error=None,
            elapsed_seconds=1.23456,
            args=args,
        )

        self.assertEqual(
            result["source_image_id"], "00001__aircraft_carrier_01s__aaaa1111"
        )

    def test_background_train_result_records_include_source_image_id(self) -> None:
        record = runner.validate_prompt_record(BACKGROUND_TRAIN_RECORD, "background")
        args = Namespace(seed=0, steps=4, guidance_scale=1.0)

        result = runner.result_record(
            record,
            status="success",
            output_path=Path("/tmp/out.png"),
            error=None,
            elapsed_seconds=1.23456,
            args=args,
        )

        self.assertEqual(
            result["source_image_id"], "00001__aircraft_carrier_01s__aaaa1111"
        )

    def test_removal_train_result_records_include_source_image_id(self) -> None:
        record = runner.validate_prompt_record(REMOVAL_TRAIN_RECORD, "removal")
        args = Namespace(seed=0, steps=4, guidance_scale=1.0)

        result = runner.result_record(
            record,
            status="success",
            output_path=Path("/tmp/out.png"),
            error=None,
            elapsed_seconds=1.23456,
            args=args,
        )

        self.assertEqual(
            result["source_image_id"], "00001__aircraft_carrier_01s__aaaa1111"
        )

    def test_prepare_records_skips_existing_outputs_unless_force_is_set(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            dataset_root = Path(tmp_dir_str) / "dataset"
            record = runner.validate_prompt_record(ATTRIBUTE_RECORD, "attribute")
            output_path = runner.build_dataset_paths(
                record, dataset_root=dataset_root
            ).output_path
            output_path.parent.mkdir(parents=True)
            output_path.write_bytes(b"already generated")

            pending, skipped = runner.prepare_records(
                [record],
                dataset_root=dataset_root,
                force=False,
                limit=None,
            )
            forced_pending, forced_skipped = runner.prepare_records(
                [record],
                dataset_root=dataset_root,
                force=True,
                limit=None,
            )

        self.assertEqual(pending, [])
        self.assertEqual(skipped, 1)
        self.assertEqual(forced_pending, [record])
        self.assertEqual(forced_skipped, 0)

    def test_shard_records_splits_by_stable_record_order(self) -> None:
        records = [
            {**ATTRIBUTE_RECORD, "concept_id": f"{index:05d}"} for index in range(5)
        ]

        shard_0 = runner.shard_records(records, num_shards=2, shard_index=0)
        shard_1 = runner.shard_records(records, num_shards=2, shard_index=1)

        self.assertEqual(
            [record["concept_id"] for record in shard_0], ["00000", "00002", "00004"]
        )
        self.assertEqual(
            [record["concept_id"] for record in shard_1], ["00001", "00003"]
        )

    def test_dry_run_does_not_load_flux_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            attribute_path = tmp_dir / "attribute.jsonl"
            replacement_path = tmp_dir / "replacement.jsonl"
            background_path = tmp_dir / "background.jsonl"
            removal_path = tmp_dir / "removal.jsonl"
            write_jsonl(attribute_path, [ATTRIBUTE_RECORD])
            write_jsonl(replacement_path, [REPLACEMENT_RECORD])
            write_jsonl(background_path, [BACKGROUND_RECORD])
            write_jsonl(removal_path, [REMOVAL_RECORD])

            with (
                patch.object(runner, "load_flux_pipeline") as load_mock,
                patch("builtins.print"),
            ):
                exit_code = runner.main(
                    [
                        "--attribute-jsonl",
                        str(attribute_path),
                        "--replacement-jsonl",
                        str(replacement_path),
                        "--background-jsonl",
                        str(background_path),
                        "--removal-jsonl",
                        str(removal_path),
                        "--output-root",
                        str(tmp_dir / "dataset"),
                        "--run-id",
                        "sanity_seed0_steps4",
                        "--dry-run",
                    ]
                )

        self.assertEqual(exit_code, 0)
        load_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
