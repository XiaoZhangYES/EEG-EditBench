"""Build the portable EEG-EditBench manifest from a formal research manifest."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any


EDIT_TYPES = {"attribute", "background", "replacement", "removal"}
REQUIRED_FIELDS = {
    "record_id",
    "concept_id",
    "raw_concept",
    "edit_type",
    "target_key",
    "source_image_path",
    "edited_image_path",
    "edit_prompt",
}


def _require_text(record: Mapping[str, Any], key: str, *, line_number: int) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"line {line_number}: {key} must be a non-empty string")
    return value.strip()


def _public_path(*parts: str) -> str:
    return str(PurePosixPath("data", "images", *parts))


def make_portable_record(
    record: Mapping[str, Any],
    *,
    images_root: Path,
    line_number: int,
) -> dict[str, Any]:
    missing = sorted(REQUIRED_FIELDS - set(record))
    if missing:
        raise ValueError(f"line {line_number}: missing fields: {', '.join(missing)}")

    concept_id = _require_text(record, "concept_id", line_number=line_number)
    edit_type = _require_text(record, "edit_type", line_number=line_number)
    if edit_type not in EDIT_TYPES:
        raise ValueError(f"line {line_number}: unsupported edit_type: {edit_type}")

    source_path = Path(
        _require_text(record, "source_image_path", line_number=line_number)
    )
    edited_path = Path(
        _require_text(record, "edited_image_path", line_number=line_number)
    )
    concept_dir = source_path.parent.name
    if not concept_dir.startswith(f"{concept_id}_"):
        raise ValueError(
            f"line {line_number}: source directory {concept_dir!r} does not match "
            f"concept_id {concept_id!r}"
        )

    release_source = images_root / concept_dir / source_path.name
    release_edit = images_root / concept_dir / edit_type / edited_path.name
    if not release_source.is_file():
        raise FileNotFoundError(
            f"line {line_number}: source image missing: {release_source}"
        )
    if not release_edit.is_file():
        raise FileNotFoundError(
            f"line {line_number}: edited image missing: {release_edit}"
        )

    portable = dict(record)
    portable["source_image_path"] = _public_path(concept_dir, source_path.name)
    portable["edited_image_path"] = _public_path(
        concept_dir, edit_type, edited_path.name
    )
    return portable


def build_portable_manifest(
    *,
    input_manifest: Path,
    images_root: Path,
    output: Path,
    overwrite: bool = False,
) -> int:
    if not input_manifest.is_file():
        raise FileNotFoundError(f"input manifest does not exist: {input_manifest}")
    if not images_root.is_dir():
        raise FileNotFoundError(f"images root does not exist: {images_root}")
    if output.exists() and not overwrite:
        raise FileExistsError(
            f"output already exists: {output}; pass --force to replace it"
        )

    portable_records: list[dict[str, Any]] = []
    record_ids: set[str] = set()
    with input_manifest.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            parsed = json.loads(line)
            if not isinstance(parsed, Mapping):
                raise ValueError(f"line {line_number}: record must be a JSON object")
            portable = make_portable_record(
                parsed,
                images_root=images_root,
                line_number=line_number,
            )
            record_id = _require_text(portable, "record_id", line_number=line_number)
            if record_id in record_ids:
                raise ValueError(
                    f"line {line_number}: duplicate record_id: {record_id}"
                )
            record_ids.add(record_id)
            portable_records.append(portable)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record in portable_records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True))
            handle.write("\n")
    return len(portable_records)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--images-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    count = build_portable_manifest(
        input_manifest=args.input_manifest,
        images_root=args.images_root,
        output=args.output,
        overwrite=args.force,
    )
    print(f"Wrote {count} records to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
