from __future__ import annotations

import json
from pathlib import Path

from construction.result_manifest import build_result_manifest
from construction.source_manifest import build_source_manifest


def test_source_manifest_deduplicates_benchmark_records(tmp_path: Path) -> None:
    benchmark = tmp_path / "benchmark.jsonl"
    record = {
        "concept_id": "00001",
        "raw_concept": "cup",
        "source_image_path": "data/images/00001_cup/cup.jpg",
    }
    benchmark.write_text(
        json.dumps({**record, "record_id": "a"})
        + "\n"
        + json.dumps({**record, "record_id": "b"})
        + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "sources.jsonl"

    assert build_source_manifest(benchmark, output) == 1
    assert json.loads(output.read_text(encoding="utf-8")) == {
        "concept_id": "00001",
        "raw_concept": "cup",
        "image_path": "data/images/00001_cup/cup.jpg",
    }


def test_result_manifest_keeps_successes_and_builds_target_key(tmp_path: Path) -> None:
    results = tmp_path / "results.jsonl"
    success = {
        "status": "success",
        "concept_id": "00001",
        "raw_concept": "cup",
        "edit_type": "attribute",
        "target": {"target_attribute": "blue", "attribute_type": "color"},
        "source_image_path": "data/images/00001_cup/cup.jpg",
        "edited_image_path": "outputs/00001_cup/attribute/cup__color_blue.png",
        "edit_prompt": "Change the cup to blue.",
    }
    failure = {**success, "status": "failure"}
    results.write_text(
        json.dumps(success) + "\n" + json.dumps(failure) + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "manifest.jsonl"

    assert build_result_manifest([results], output) == 1
    record = json.loads(output.read_text(encoding="utf-8"))
    assert record["record_id"] == "00001:attribute:cup__color_blue.png"
    assert record["target_key"] == "attribute_type=color|target_attribute=blue"
