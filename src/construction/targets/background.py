from __future__ import annotations

from ..prompt_loader import render_prompt

import json
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping as TypingMapping, Optional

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


CANONICAL_FILENAME = "background_generation.jsonl"
RAW_FILENAME = "background_generation_raw.jsonl"

MODEL_SCHEMA_KEYS = (
    "background_scene_edits",
    "insufficient",
)
CANONICAL_SCHEMA_KEYS = (
    "concept_id",
    "raw_concept",
    "background_scene_edits",
    "insufficient",
)
BACKGROUND_ENTRY_KEYS = ("target_scene", "rationale")
INSUFFICIENT_KEYS = ("reason",)


# ---------------------------------------------------------------------------
# Exception classes (inherit from pipeline base classes)
# ---------------------------------------------------------------------------


class BackgroundGenerationError(PipelineError):
    """Base exception for background-generation failures."""


class BackgroundGenerationParseError(BackgroundGenerationError, PipelineParseError):
    """Raised when a model response cannot be parsed as one JSON object."""


class BackgroundGenerationValidationError(
    BackgroundGenerationError, PipelineValidationError
):
    """Raised when a parsed background-generation record violates the schema."""


# ---------------------------------------------------------------------------
# Wrapped common functions (raise BackgroundGenerationError)
# ---------------------------------------------------------------------------


def parse_model_json(text: str) -> dict[str, Any]:
    return _parse_model_json_common(
        text, parse_error_class=BackgroundGenerationParseError
    )


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return pipeline_common.read_jsonl(path, error_class=BackgroundGenerationError)


def read_successful_concept_ids(canonical_path: Path) -> set[str]:
    return pipeline_common.read_successful_concept_ids(
        canonical_path, read_jsonl_fn=read_jsonl
    )


def prepare_run_records(
    source_records: List[Dict[str, Any]],
    canonical_path: Path,
    *,
    force: bool,
    limit: int | None,
) -> tuple[List[Dict[str, Any]], int]:
    return pipeline_common.prepare_run_records(
        source_records,
        canonical_path,
        force=force,
        limit=limit,
        read_successful_fn=read_successful_concept_ids,
        error_class=BackgroundGenerationError,
    )


# ---------------------------------------------------------------------------
# Stage-specific helpers
# ---------------------------------------------------------------------------


def _required_string(record: Mapping[str, Any], key: str) -> str:
    return _require_non_empty_string_common(
        record, key, error_class=BackgroundGenerationError
    )


def _require_non_empty_string(record: Mapping[str, Any], key: str) -> str:
    return _require_non_empty_string_common(
        record, key, error_class=BackgroundGenerationValidationError
    )


def _background_edit_entry(source_record: Mapping[str, Any]) -> Mapping[str, Any]:
    editability = source_record.get("editability")
    if not isinstance(editability, Mapping):
        raise BackgroundGenerationError("source editability must be a JSON object")
    background_edit = editability.get("background_edit")
    if not isinstance(background_edit, Mapping):
        raise BackgroundGenerationError(
            "source editability.background_edit must be a JSON object"
        )
    return background_edit


def _format_retry_feedback(
    validation_errors: List[str] | None,
    previous_response: str | None,
) -> str:
    if not validation_errors and previous_response is None:
        return ""
    return render_prompt(
        "retry/background_target.md",
        errors_json=json.dumps(validation_errors or [], ensure_ascii=False, indent=2),
        previous_response=previous_response
        if isinstance(previous_response, str)
        else "null",
    )


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------


def build_background_generation_prompt(
    source_record: Mapping[str, Any],
    validation_errors: List[str] | None = None,
    previous_response: str | None = None,
) -> str:
    main_object_description = _required_string(source_record, "main_object_description")
    semantic_description = _required_string(source_record, "semantic_description")
    attribute_description = _required_string(source_record, "attribute_description")
    spatial_description = _required_string(source_record, "spatial_description")
    background_description = _required_string(source_record, "background_description")
    background_edit = _background_edit_entry(source_record)
    background_edit_status = background_edit.get("status")
    background_edit_reason = background_edit.get("reason")
    if background_edit_status not in {"accept", "borderline", "reject"}:
        raise BackgroundGenerationError(
            "background_edit.status must be accept, borderline, or reject"
        )
    if background_edit_status == "accept":
        reason_text = "null"
    elif isinstance(background_edit_reason, str) and background_edit_reason.strip():
        reason_text = background_edit_reason.strip()
    else:
        raise BackgroundGenerationError(
            "background_edit.reason must be present for borderline or reject"
        )

    return render_prompt(
        "target_generation/background.md",
        main_object_description=main_object_description,
        semantic_description=semantic_description,
        attribute_description=attribute_description,
        spatial_description=spatial_description,
        background_description=background_description,
        background_edit_status=background_edit_status,
        reason_text=reason_text,
        retry_feedback=_format_retry_feedback(validation_errors, previous_response),
    )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _validate_background_entries(record: Mapping[str, Any]) -> list[dict[str, str]]:
    value = record.get("background_scene_edits")
    if not isinstance(value, list):
        raise BackgroundGenerationValidationError(
            "background_scene_edits must be a JSON array"
        )

    validated: list[dict[str, str]] = []
    for index, item in enumerate(value, start=1):
        if not isinstance(item, Mapping):
            raise BackgroundGenerationValidationError(
                f"background_scene_edits[{index}] must be a JSON object"
            )
        if set(item.keys()) != set(BACKGROUND_ENTRY_KEYS):
            raise BackgroundGenerationValidationError(
                f"background_scene_edits[{index}] keys must exactly match {list(BACKGROUND_ENTRY_KEYS)}"
            )
        target_scene = _require_non_empty_string(item, "target_scene")
        rationale = _require_non_empty_string(item, "rationale")
        validated.append({"target_scene": target_scene, "rationale": rationale})
    return validated


def _validate_insufficient(record: Mapping[str, Any]) -> dict[str, str | None]:
    value = record.get("insufficient")
    if not isinstance(value, Mapping):
        raise BackgroundGenerationValidationError("insufficient must be a JSON object")
    if set(value.keys()) != set(INSUFFICIENT_KEYS):
        raise BackgroundGenerationValidationError(
            f"insufficient keys must exactly match {list(INSUFFICIENT_KEYS)}"
        )
    reason = value.get("reason")
    if reason is None:
        return {"reason": None}
    if not isinstance(reason, str) or not reason.strip():
        raise BackgroundGenerationValidationError(
            "insufficient.reason must be null or a non-empty string"
        )
    return {"reason": reason}


def validate_background_record(
    record: Mapping[str, Any],
    source_record: Mapping[str, Any],
) -> dict[str, Any]:
    if not isinstance(record, Mapping):
        raise BackgroundGenerationValidationError("record must be a JSON object")
    if set(record.keys()) != set(MODEL_SCHEMA_KEYS):
        raise BackgroundGenerationValidationError(
            f"schema keys must exactly match {list(MODEL_SCHEMA_KEYS)}"
        )

    concept_id = _required_string(source_record, "concept_id")
    raw_concept = _required_string(source_record, "raw_concept")
    background_entries = _validate_background_entries(record)
    insufficient = _validate_insufficient(record)
    reason = insufficient["reason"]
    status = _background_edit_entry(source_record).get("status")

    if status == "accept" and len(background_entries) != 1:
        raise BackgroundGenerationValidationError(
            "accept source records must contain exactly one background_scene_edits item"
        )

    if background_entries:
        if len(background_entries) != 1:
            raise BackgroundGenerationValidationError(
                "background_scene_edits must contain exactly one item"
            )
        if reason is not None:
            raise BackgroundGenerationValidationError(
                "insufficient.reason must be null when background_scene_edits is non-empty"
            )
    else:
        if not isinstance(reason, str) or not reason.strip():
            raise BackgroundGenerationValidationError(
                "insufficient.reason must be a non-empty string when background_scene_edits is empty"
            )
    if status == "reject":
        if background_entries:
            raise BackgroundGenerationValidationError(
                "reject source records must have an empty background_scene_edits array"
            )
        if not isinstance(reason, str) or not reason.strip():
            raise BackgroundGenerationValidationError(
                "reject source records must provide insufficient.reason"
            )

    canonical = {
        "concept_id": concept_id,
        "raw_concept": raw_concept,
        "background_scene_edits": background_entries,
        "insufficient": insufficient,
    }
    for key in ("source_image_id", "image_path"):
        value = source_record.get(key)
        if isinstance(value, str) and value.strip():
            canonical[key] = value
    return canonical


def build_reject_background_record(source_record: Mapping[str, Any]) -> dict[str, Any]:
    reason = _background_edit_entry(source_record).get("reason")
    reason_text = (
        reason
        if isinstance(reason, str) and reason.strip()
        else "The source background is not suitable for background editing."
    )
    return {
        "background_scene_edits": [],
        "insufficient": {"reason": reason_text},
    }


# ---------------------------------------------------------------------------
# Source record reading
# ---------------------------------------------------------------------------


def read_source_records(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise BackgroundGenerationError(
            f"source understanding path does not exist: {path}"
        )
    records = read_jsonl(path)
    for index, record in enumerate(records, start=1):
        for key in (
            "concept_id",
            "raw_concept",
            "main_object_description",
            "semantic_description",
            "attribute_description",
            "spatial_description",
            "background_description",
        ):
            value = record.get(key)
            if not isinstance(value, str) or not value.strip():
                raise BackgroundGenerationError(
                    f"{path}: source record {index} {key} must be a non-empty string"
                )
        _background_edit_entry(record)
    return records


# ---------------------------------------------------------------------------
# Audit record builder (stage-specific wrapper)
# ---------------------------------------------------------------------------


def _build_raw_audit_record(
    source_record: Mapping[str, Any],
    *,
    status: str,
    generation_mode: str,
    attempt_count: int,
    raw_model_response: Any,
    parsed_record: Mapping[str, Any] | None,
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


def run_background_generation_batch(
    source_records: List[Dict[str, Any]],
    *,
    infer_one: InferOne,
    output_dir: Path,
    runtime: RuntimeConfig,
    retries: int,
    overwrite_output: bool = False,
) -> BatchSummary:
    validate_retries(retries, error_class=BackgroundGenerationError)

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
        status = _background_edit_entry(source_record).get("status")

        if status == "reject":
            parsed_record = validate_background_record(
                build_reject_background_record(source_record),
                source_record,
            )
            elapsed_seconds = time.monotonic() - started_at
            append_jsonl(canonical_path, parsed_record)
            append_jsonl(
                raw_path,
                _build_raw_audit_record(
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
        parsed_record: Dict[str, Any] | None = None
        attempt_count = 0

        for _ in range(retries + 1):
            attempt_count += 1
            try:
                raw_model_response = infer_one(
                    source_record, errors, raw_model_response
                )
                parsed = parse_model_json(raw_model_response)
                parsed_record = validate_background_record(parsed, source_record)
            except BackgroundGenerationError as error:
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
                _build_raw_audit_record(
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
            _build_raw_audit_record(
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
