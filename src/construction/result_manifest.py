"""Convert successful image-generation results into a quality/evaluation manifest."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


REQUIRED_FIELDS = (
    "concept_id",
    "raw_concept",
    "edit_type",
    "source_image_path",
    "edited_image_path",
    "edit_prompt",
)


def _text(record: Mapping[str, Any], key: str, context: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context}: {key} must be a non-empty string")
    return value.strip()


def _target_key(target: Mapping[str, Any]) -> str:
    parts = []
    for key in sorted(target):
        value = target[key]
        rendered = (
            value
            if isinstance(value, (str, int, float, bool))
            else json.dumps(value, ensure_ascii=False, sort_keys=True)
        )
        parts.append(f"{key}={rendered}")
    return "|".join(parts)


def result_to_manifest_record(
    record: Mapping[str, Any], context: str
) -> dict[str, str] | None:
    if record.get("status") != "success":
        return None
    values = {key: _text(record, key, context) for key in REQUIRED_FIELDS}
    target = record.get("target")
    if not isinstance(target, Mapping):
        raise ValueError(f"{context}: target must be a JSON object")
    return {
        "record_id": f"{values['concept_id']}:{values['edit_type']}:{Path(values['edited_image_path']).name}",
        "concept_id": values["concept_id"],
        "raw_concept": values["raw_concept"],
        "edit_type": values["edit_type"],
        "target_key": _target_key(target),
        "source_image_path": values["source_image_path"],
        "edited_image_path": values["edited_image_path"],
        "edit_prompt": values["edit_prompt"],
    }


def build_result_manifest(results_paths: Sequence[Path], output: Path) -> int:
    records: list[dict[str, str]] = []
    seen: set[str] = set()
    for path in results_paths:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                parsed = json.loads(line)
                if not isinstance(parsed, Mapping):
                    raise ValueError(
                        f"{path}:{line_number}: record must be a JSON object"
                    )
                record = result_to_manifest_record(parsed, f"{path}:{line_number}")
                if record is None:
                    continue
                if record["record_id"] in seen:
                    raise ValueError(f"duplicate record_id: {record['record_id']}")
                seen.add(record["record_id"])
                records.append(record)

    records.sort(key=lambda item: (item["concept_id"], item["record_id"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True))
            handle.write("\n")
    return len(records)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/dataset_build/manifests/object_edit_manifest_all.jsonl"),
    )
    args = parser.parse_args(argv)
    count = build_result_manifest(args.results, args.output)
    print(f"Wrote {count} records to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
