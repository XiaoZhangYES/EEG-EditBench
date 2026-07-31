from __future__ import annotations

from ..prompt_loader import render_prompt

import json
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping as TypingMapping, Optional, Tuple

from ..common.pipeline_common import (
    BatchSummary,
    PipelineError,
    PipelineParseError,
    PipelineValidationError,
    RuntimeConfig,
    append_jsonl,
    build_raw_audit_record_base,
    parse_model_json as _parse_model_json_common,
    require_non_empty_string as _require_non_empty_string_common,
    runtime_payload,
    validate_retries,
)
from ..common import pipeline_common


CANONICAL_FILENAME = "removal_generation.jsonl"
RAW_FILENAME = "removal_generation_raw.jsonl"

MODEL_SCHEMA_KEYS = (
    "removal_edits",
    "insufficient",
)
CANONICAL_SCHEMA_KEYS = (
    "source_image_id",
    "image_path",
    "concept_id",
    "raw_concept",
    "removal_edits",
    "insufficient",
)
REMOVAL_ENTRY_KEYS = ("removal_target", "fill_strategy", "rationale")
INSUFFICIENT_KEYS = ("reason",)
REMOVAL_EDIT_VALUES = ("accept", "borderline", "reject")
REMOVAL_EDIT_ENTRY_KEYS = ("status", "reason")
SOURCE_CONTEXT_KEYS = (
    "concept_id",
    "raw_concept",
    "main_object_description",
    "semantic_description",
    "attribute_description",
    "spatial_description",
    "background_description",
)


# ---------------------------------------------------------------------------
# Exception classes (inherit from pipeline base classes)
# ---------------------------------------------------------------------------


class RemovalGenerationError(PipelineError):
    """Base exception for removal-generation failures."""


class RemovalGenerationParseError(RemovalGenerationError, PipelineParseError):
    """Raised when a model response cannot be parsed as one JSON object."""


class RemovalGenerationValidationError(RemovalGenerationError, PipelineValidationError):
    """Raised when a parsed removal-generation record violates the schema."""


# ---------------------------------------------------------------------------
# Wrapped common functions (raise RemovalGenerationError)
# ---------------------------------------------------------------------------


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Read a UTF-8 JSONL file as a list of JSON objects."""
    return pipeline_common.read_jsonl(path, error_class=RemovalGenerationError)


def read_successful_concept_ids(canonical_path: Path) -> set[str]:
    """Return concept ids already present in the canonical success JSONL."""
    return pipeline_common.read_successful_concept_ids(
        canonical_path, read_jsonl_fn=read_jsonl
    )


def prepare_run_records(
    source_records: List[Dict[str, Any]],
    canonical_path: Path,
    *,
    force: bool,
    limit: Optional[int],
) -> Tuple[List[Dict[str, Any]], int]:
    """Filter manifest records for a resumable removal-generation run."""
    return pipeline_common.prepare_run_records(
        source_records,
        canonical_path,
        force=force,
        limit=limit,
        read_successful_fn=read_successful_concept_ids,
        error_class=RemovalGenerationError,
    )


def parse_model_json(text: str) -> dict[str, Any]:
    """Parse a plain, fenced, or JSON-containing model response."""
    return _parse_model_json_common(text, parse_error_class=RemovalGenerationParseError)


# ---------------------------------------------------------------------------
# Stage-specific helpers
# ---------------------------------------------------------------------------


def _required_string(record: Mapping[str, Any], key: str) -> str:
    return _require_non_empty_string_common(
        record, key, error_class=RemovalGenerationError
    )


def _require_non_empty_string(record: Mapping[str, Any], key: str) -> str:
    return _require_non_empty_string_common(
        record, key, error_class=RemovalGenerationValidationError
    )


def _removal_edit_entry(source_record: Mapping[str, Any]) -> Mapping[str, Any]:
    editability = source_record.get("editability")
    if not isinstance(editability, Mapping):
        raise RemovalGenerationError("source editability must be a JSON object")
    removal_edit = editability.get("removal_edit")
    if not isinstance(removal_edit, Mapping):
        raise RemovalGenerationError(
            "source editability.removal_edit must be a JSON object"
        )
    if set(removal_edit.keys()) != set(REMOVAL_EDIT_ENTRY_KEYS):
        raise RemovalGenerationError(
            f"source editability.removal_edit keys must exactly match {list(REMOVAL_EDIT_ENTRY_KEYS)}"
        )
    status = removal_edit.get("status")
    if status not in REMOVAL_EDIT_VALUES:
        raise RemovalGenerationError(
            f"source editability.removal_edit.status must be one of {list(REMOVAL_EDIT_VALUES)}"
        )
    reason = removal_edit.get("reason")
    if status == "accept":
        if reason is not None:
            raise RemovalGenerationError(
                "source editability.removal_edit.reason must be null when status is accept"
            )
    elif not isinstance(reason, str) or not reason.strip():
        raise RemovalGenerationError(
            "source editability.removal_edit.reason must be a non-empty string when status is borderline or reject"
        )
    return removal_edit


def _format_retry_feedback(
    validation_errors: Optional[List[str]],
    previous_response: Optional[str],
) -> str:
    if not validation_errors and previous_response is None:
        return ""
    return render_prompt(
        "retry/removal_target.md",
        errors_json=json.dumps(validation_errors or [], ensure_ascii=False, indent=2),
        previous_response=previous_response
        if isinstance(previous_response, str)
        else "null",
    )


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------


def build_removal_generation_prompt(
    source_record: Mapping[str, Any],
    validation_errors: Optional[List[str]] = None,
    previous_response: Optional[str] = None,
) -> str:
    main_object_description = _required_string(source_record, "main_object_description")
    semantic_description = _required_string(source_record, "semantic_description")
    attribute_description = _required_string(source_record, "attribute_description")
    spatial_description = _required_string(source_record, "spatial_description")
    background_description = _required_string(source_record, "background_description")
    raw_concept = _required_string(source_record, "raw_concept")
    removal_edit = _removal_edit_entry(source_record)
    removal_edit_status = removal_edit.get("status")
    removal_edit_reason = removal_edit.get("reason")
    if removal_edit_status == "accept":
        reason_text = "null"
    elif isinstance(removal_edit_reason, str):
        reason_text = removal_edit_reason.strip()
    else:
        raise RemovalGenerationError(
            "removal_edit.reason must be present for borderline or reject"
        )

    return render_prompt(
        "target_generation/removal.md",
        raw_concept=raw_concept,
        main_object_description=main_object_description,
        semantic_description=semantic_description,
        attribute_description=attribute_description,
        spatial_description=spatial_description,
        background_description=background_description,
        removal_edit_status=removal_edit_status,
        reason_text=reason_text,
        retry_feedback=_format_retry_feedback(validation_errors, previous_response),
    )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _validate_removal_entries(record: Mapping[str, Any]) -> list[dict[str, str]]:
    value = record.get("removal_edits")
    if not isinstance(value, list):
        raise RemovalGenerationValidationError("removal_edits must be a JSON array")
    if len(value) > 1:
        raise RemovalGenerationValidationError(
            "removal_edits must contain at most one item"
        )

    validated: list[dict[str, str]] = []
    for index, item in enumerate(value, start=1):
        if not isinstance(item, Mapping):
            raise RemovalGenerationValidationError(
                f"removal_edits[{index}] must be a JSON object"
            )
        if set(item.keys()) != set(REMOVAL_ENTRY_KEYS):
            raise RemovalGenerationValidationError(
                f"removal_edits[{index}] keys must exactly match {list(REMOVAL_ENTRY_KEYS)}"
            )
        validated.append(
            {
                "removal_target": _require_non_empty_string(item, "removal_target"),
                "fill_strategy": _require_non_empty_string(item, "fill_strategy"),
                "rationale": _require_non_empty_string(item, "rationale"),
            }
        )
    return validated


def _validate_insufficient(record: Mapping[str, Any]) -> Dict[str, Optional[str]]:
    value = record.get("insufficient")
    if not isinstance(value, Mapping):
        raise RemovalGenerationValidationError("insufficient must be a JSON object")
    if set(value.keys()) != set(INSUFFICIENT_KEYS):
        raise RemovalGenerationValidationError(
            f"insufficient keys must exactly match {list(INSUFFICIENT_KEYS)}"
        )
    reason = value.get("reason")
    if reason is None:
        return {"reason": None}
    if not isinstance(reason, str) or not reason.strip():
        raise RemovalGenerationValidationError(
            "insufficient.reason must be null or a non-empty string"
        )
    return {"reason": reason}


def validate_removal_record(
    record: Mapping[str, Any],
    source_record: Mapping[str, Any],
) -> Dict[str, Any]:
    if not isinstance(record, Mapping):
        raise RemovalGenerationValidationError("record must be a JSON object")
    if set(record.keys()) != set(MODEL_SCHEMA_KEYS):
        raise RemovalGenerationValidationError(
            f"schema keys must exactly match {list(MODEL_SCHEMA_KEYS)}"
        )

    removal_edits = _validate_removal_entries(record)
    insufficient = _validate_insufficient(record)
    status = _removal_edit_entry(source_record).get("status")
    reason = insufficient["reason"]

    if status == "accept" and len(removal_edits) != 1:
        raise RemovalGenerationValidationError(
            "accept source records must contain exactly one removal_edits item"
        )

    if removal_edits and insufficient["reason"] is not None:
        raise RemovalGenerationValidationError(
            "insufficient.reason must be null when removal_edits is non-empty"
        )
    if not removal_edits and insufficient["reason"] is None:
        raise RemovalGenerationValidationError(
            "insufficient.reason must be a non-empty string when removal_edits is empty"
        )
    if status == "reject":
        if removal_edits:
            raise RemovalGenerationValidationError(
                "reject source records must have an empty removal_edits array"
            )
        if not isinstance(reason, str) or not reason.strip():
            raise RemovalGenerationValidationError(
                "reject source records must provide insufficient.reason"
            )

    validated = {
        "concept_id": _required_string(source_record, "concept_id"),
        "raw_concept": _required_string(source_record, "raw_concept"),
        "removal_edits": removal_edits,
        "insufficient": insufficient,
    }
    source_image_id = source_record.get("source_image_id")
    if isinstance(source_image_id, str) and source_image_id.strip():
        validated["source_image_id"] = source_image_id
    image_path = source_record.get("image_path")
    if isinstance(image_path, str) and image_path.strip():
        validated["image_path"] = image_path
    return validated


def build_reject_removal_record(source_record: Mapping[str, Any]) -> dict[str, Any]:
    reason = _removal_edit_entry(source_record).get("reason")
    reason_text = (
        reason
        if isinstance(reason, str) and reason.strip()
        else "The source object is not suitable for object removal."
    )
    return {
        "removal_edits": [],
        "insufficient": {"reason": reason_text},
    }


# ---------------------------------------------------------------------------
# Source record reading
# ---------------------------------------------------------------------------


def read_source_records(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise RemovalGenerationError(
            f"source understanding path does not exist: {path}"
        )
    records = read_jsonl(path)
    for index, record in enumerate(records, start=1):
        for key in SOURCE_CONTEXT_KEYS:
            value = record.get(key)
            if not isinstance(value, str) or not value.strip():
                raise RemovalGenerationError(
                    f"{path}: source record {index} {key} must be a non-empty string"
                )
        _removal_edit_entry(record)
    return records


# ---------------------------------------------------------------------------
# Audit record builder (stage-specific wrapper)
# ---------------------------------------------------------------------------


def build_raw_audit_record(
    source_record: Mapping[str, Any],
    *,
    status: str,
    generation_mode: str,
    attempt_count: int,
    raw_model_response: Any,
    parsed_record: Optional[Mapping[str, Any]],
    errors: List[str],
    runtime: Mapping[str, Any],
) -> Dict[str, Any]:
    extra_fields: Dict[str, Any] = {}
    image_path = source_record.get("image_path")
    if isinstance(image_path, str) and image_path.strip():
        extra_fields["image_path"] = image_path
    return build_raw_audit_record_base(
        source_record,
        status=status,
        generation_mode=generation_mode,
        attempt_count=attempt_count,
        raw_model_response=raw_model_response,
        parsed_record=parsed_record,
        errors=errors,
        runtime=runtime,
        extra_fields=extra_fields,
    )


# ---------------------------------------------------------------------------
# Batch processing
# ---------------------------------------------------------------------------

InferOne = Callable[[TypingMapping[str, Any], List[str], Optional[str]], str]


def run_removal_generation_batch(
    source_records: List[Dict[str, Any]],
    *,
    infer_one: InferOne,
    output_dir: Path,
    runtime: RuntimeConfig,
    retries: int,
    overwrite_output: bool = False,
) -> BatchSummary:
    """Run removal-generation inference with retries and raw audit JSONL output."""
    validate_retries(retries, error_class=RemovalGenerationError)

    records = list(source_records)
    summary = BatchSummary(total=len(records))
    canonical_path = output_dir / CANONICAL_FILENAME
    raw_path = output_dir / RAW_FILENAME
    if overwrite_output:
        for path in (canonical_path, raw_path):
            if path.exists():
                path.unlink()

    for source_record in records:
        summary.processed += 1
        started_at = time.monotonic()
        status = _removal_edit_entry(source_record).get("status")

        if status == "reject":
            parsed_record = validate_removal_record(
                build_reject_removal_record(source_record),
                source_record,
            )
            elapsed_seconds = time.monotonic() - started_at
            append_jsonl(canonical_path, parsed_record)
            append_jsonl(
                raw_path,
                build_raw_audit_record(
                    source_record,
                    status="success",
                    generation_mode="deterministic_reject",
                    attempt_count=0,
                    raw_model_response=None,
                    parsed_record=parsed_record,
                    errors=[],
                    runtime=runtime_payload(runtime, elapsed_seconds),
                ),
            )
            summary.succeeded += 1
            continue

        errors: List[str] = []
        raw_model_response: Any = None
        parsed_record: Optional[Dict[str, Any]] = None
        attempt_count = 0

        for _ in range(retries + 1):
            attempt_count += 1
            try:
                previous_response = (
                    raw_model_response if isinstance(raw_model_response, str) else None
                )
                raw_model_response = infer_one(
                    source_record, list(errors), previous_response
                )
                parsed = parse_model_json(raw_model_response)
                parsed_record = validate_removal_record(parsed, source_record)
            except RemovalGenerationError as error:
                errors.append(str(error))
            except Exception as error:
                errors.append(str(error))
            else:
                break

        elapsed_seconds = time.monotonic() - started_at
        if parsed_record is not None:
            append_jsonl(canonical_path, parsed_record)
            append_jsonl(
                raw_path,
                build_raw_audit_record(
                    source_record,
                    status="success",
                    generation_mode="model",
                    attempt_count=attempt_count,
                    raw_model_response=raw_model_response,
                    parsed_record=parsed_record,
                    errors=[],
                    runtime=runtime_payload(runtime, elapsed_seconds),
                ),
            )
            summary.succeeded += 1
            continue

        append_jsonl(
            raw_path,
            build_raw_audit_record(
                source_record,
                status="failure",
                generation_mode="model",
                attempt_count=attempt_count,
                raw_model_response=raw_model_response,
                parsed_record=None,
                errors=errors,
                runtime=runtime_payload(runtime, elapsed_seconds),
            ),
        )
        summary.failed += 1

    return summary
