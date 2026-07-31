from __future__ import annotations

import json
from pathlib import Path

import pytest

from construction.manifest import build_portable_manifest


def _record(source: Path, edited: Path) -> dict[str, str]:
    return {
        "record_id": "00001:attribute:edited.png",
        "concept_id": "00001",
        "raw_concept": "aircraft_carrier",
        "edit_type": "attribute",
        "target_key": "attribute_type=color|target_attribute=navy blue",
        "source_image_path": str(source),
        "edited_image_path": str(edited),
        "edit_prompt": "Change the color to navy blue.",
    }


def test_build_portable_manifest_replaces_absolute_paths(tmp_path: Path) -> None:
    images_root = tmp_path / "images"
    concept_dir = images_root / "00001_aircraft_carrier"
    source = concept_dir / "aircraft_carrier_06s.jpg"
    edited = concept_dir / "attribute" / "edited.png"
    edited.parent.mkdir(parents=True)
    source.write_bytes(b"source")
    edited.write_bytes(b"edited")

    input_manifest = tmp_path / "formal.jsonl"
    input_manifest.write_text(
        json.dumps(_record(source, edited)) + "\n", encoding="utf-8"
    )
    output = tmp_path / "public.jsonl"

    count = build_portable_manifest(
        input_manifest=input_manifest,
        images_root=images_root,
        output=output,
    )

    assert count == 1
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["source_image_path"] == (
        "data/images/00001_aircraft_carrier/aircraft_carrier_06s.jpg"
    )
    assert result["edited_image_path"] == (
        "data/images/00001_aircraft_carrier/attribute/edited.png"
    )
    assert result["edit_prompt"] == "Change the color to navy blue."


def test_build_portable_manifest_requires_release_images(tmp_path: Path) -> None:
    images_root = tmp_path / "images"
    images_root.mkdir()
    source = tmp_path / "00001_aircraft_carrier" / "aircraft_carrier_06s.jpg"
    edited = tmp_path / "00001_aircraft_carrier" / "attribute" / "edited.png"
    input_manifest = tmp_path / "formal.jsonl"
    input_manifest.write_text(
        json.dumps(_record(source, edited)) + "\n", encoding="utf-8"
    )

    with pytest.raises(FileNotFoundError, match="source image missing"):
        build_portable_manifest(
            input_manifest=input_manifest,
            images_root=images_root,
            output=tmp_path / "public.jsonl",
        )
