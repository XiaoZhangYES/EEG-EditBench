"""Load and validate the public EEG-EditBench manifest."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any


EDIT_TYPES = {"attribute", "background", "replacement", "removal"}


@dataclass(frozen=True)
class ManifestRecord:
    record_id: str
    concept_id: str
    edit_type: str
    source_image_path: str
    edited_image_path: str


def _require_text(record: Mapping[str, Any], key: str, line_number: int) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{line_number}: {key} must be a non-empty string")
    return value.strip()


def load_manifest(path: Path) -> list[ManifestRecord]:
    if not path.is_file():
        raise FileNotFoundError(f"manifest does not exist: {path}")

    records: list[ManifestRecord] = []
    record_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            parsed = json.loads(line)
            if not isinstance(parsed, Mapping):
                raise ValueError(
                    f"{line_number}: manifest record must be a JSON object"
                )
            record = ManifestRecord(
                record_id=_require_text(parsed, "record_id", line_number),
                concept_id=_require_text(parsed, "concept_id", line_number),
                edit_type=_require_text(parsed, "edit_type", line_number),
                source_image_path=_require_text(
                    parsed, "source_image_path", line_number
                ),
                edited_image_path=_require_text(
                    parsed, "edited_image_path", line_number
                ),
            )
            if record.edit_type not in EDIT_TYPES:
                raise ValueError(
                    f"{line_number}: unsupported edit_type: {record.edit_type}"
                )
            if record.record_id in record_ids:
                raise ValueError(
                    f"{line_number}: duplicate record_id: {record.record_id}"
                )
            record_ids.add(record.record_id)
            records.append(record)

    if not records:
        raise ValueError(f"manifest is empty: {path}")
    return records
