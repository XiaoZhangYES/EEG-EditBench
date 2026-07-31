from __future__ import annotations

from ..prompt_loader import render_prompt

import json
import re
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


CANONICAL_FILENAME = "attribute_generation.jsonl"
RAW_FILENAME = "attribute_generation_raw.jsonl"

ATTRIBUTE_TYPES = (
    "color",
    "material_or_finish",
    "texture_or_pattern",
    "shape_or_size",
    "state_or_condition",
)
MODEL_SCHEMA_KEYS = (
    "color",
    "material_or_finish",
    "texture_or_pattern",
    "shape_or_size",
    "state_or_condition",
    "insufficient_attributes",
)
CANONICAL_SCHEMA_KEYS = (
    "concept_id",
    "raw_concept",
    "color",
    "material_or_finish",
    "texture_or_pattern",
    "shape_or_size",
    "state_or_condition",
    "insufficient_attributes",
)
ATTRIBUTE_ENTRY_KEYS = ("target_attribute", "rationale")
INSUFFICIENT_ENTRY_KEYS = ("attribute_type", "reason")
BANNED_INTENSITY_WORDS = frozenset(
    {
        "slightly",
        "mildly",
        "subtly",
        "gently",
        "barely",
        "modestly",
        "somewhat",
        "a bit",
        "a little",
        "marginally",
        "minor",
        "faintly",
        "negligibly",
        "imperceptibly",
    }
)


# ---------------------------------------------------------------------------
# Exception classes (inherit from pipeline base classes)
# ---------------------------------------------------------------------------


class AttributeGenerationError(PipelineError):
    """Base exception for attribute-generation failures."""


class AttributeGenerationParseError(AttributeGenerationError, PipelineParseError):
    """Raised when a model response cannot be parsed as one JSON object."""


class AttributeGenerationValidationError(
    AttributeGenerationError, PipelineValidationError
):
    """Raised when a parsed attribute-generation record violates the schema."""


# ---------------------------------------------------------------------------
# Wrapped common functions (raise AttributeGenerationError)
# ---------------------------------------------------------------------------


def parse_model_json(text: str) -> dict[str, Any]:
    return _parse_model_json_common(
        text, parse_error_class=AttributeGenerationParseError
    )


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return pipeline_common.read_jsonl(path, error_class=AttributeGenerationError)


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
        error_class=AttributeGenerationError,
    )


# ---------------------------------------------------------------------------
# Stage-specific helpers
# ---------------------------------------------------------------------------


def clean_source_concept(raw_concept: str) -> str:
    if not isinstance(raw_concept, str) or not raw_concept.strip():
        raise AttributeGenerationError("raw_concept must be a non-empty string")
    cleaned = raw_concept.strip().replace("_", " ")
    cleaned = re.sub(r"\d+$", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        raise AttributeGenerationError("cleaned concept is empty")
    return cleaned


def _required_string(record: Mapping[str, Any], key: str) -> str:
    return _require_non_empty_string_common(
        record, key, error_class=AttributeGenerationError
    )


def _attribute_edit_entry(source_record: Mapping[str, Any]) -> Mapping[str, Any]:
    editability = source_record.get("editability")
    if not isinstance(editability, Mapping):
        raise AttributeGenerationError("source editability must be a JSON object")
    attribute_edit = editability.get("attribute_edit")
    if not isinstance(attribute_edit, Mapping):
        raise AttributeGenerationError(
            "source editability.attribute_edit must be a JSON object"
        )
    return attribute_edit


def _format_retry_feedback(
    validation_errors: List[str] | None,
    previous_response: str | None,
) -> str:
    if not validation_errors and previous_response is None:
        return ""
    errors = validation_errors or []
    errors_json = json.dumps(errors, ensure_ascii=False, indent=2)
    response_text = previous_response if isinstance(previous_response, str) else "null"
    has_banned_word_error = any("banned intensity word" in error for error in errors)
    banned_word_guidance = (
        render_prompt("retry/attribute_target_banned_word.md")
        if has_banned_word_error
        else ""
    )
    return render_prompt(
        "retry/attribute_target.md",
        errors_json=errors_json,
        previous_response=response_text,
        banned_word_guidance=banned_word_guidance,
    )


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------


def build_attribute_generation_prompt(
    source_record: Mapping[str, Any],
    validation_errors: List[str] | None = None,
    previous_response: str | None = None,
) -> str:
    main_object_description = _required_string(source_record, "main_object_description")
    semantic_description = _required_string(source_record, "semantic_description")
    attribute_description = _required_string(source_record, "attribute_description")
    spatial_description = _required_string(source_record, "spatial_description")
    background_description = _required_string(source_record, "background_description")
    attribute_edit = _attribute_edit_entry(source_record)
    attribute_edit_status = attribute_edit.get("status")
    attribute_edit_reason = attribute_edit.get("reason")
    if attribute_edit_status not in {"accept", "borderline", "reject"}:
        raise AttributeGenerationError(
            "attribute_edit.status must be accept, borderline, or reject"
        )
    if attribute_edit_status == "accept":
        reason_text = "null"
    elif isinstance(attribute_edit_reason, str) and attribute_edit_reason.strip():
        reason_text = attribute_edit_reason.strip()
    else:
        raise AttributeGenerationError(
            "attribute_edit.reason must be present for borderline or reject"
        )

    return render_prompt(
        "target_generation/attribute.md",
        main_object_description=main_object_description,
        semantic_description=semantic_description,
        attribute_description=attribute_description,
        spatial_description=spatial_description,
        background_description=background_description,
        attribute_edit_status=attribute_edit_status,
        reason_text=reason_text,
        retry_feedback=_format_retry_feedback(validation_errors, previous_response),
    )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _validate_attribute_entries(
    record: Mapping[str, Any],
    attribute_type: str,
    source_clean: str,
    seen_target_attributes: set[str],
) -> list[dict[str, str]]:
    value = record.get(attribute_type)
    if not isinstance(value, list):
        raise AttributeGenerationValidationError(
            f"{attribute_type} must be a JSON array"
        )

    validated: list[dict[str, str]] = []
    for index, item in enumerate(value, start=1):
        if not isinstance(item, Mapping):
            raise AttributeGenerationValidationError(
                f"{attribute_type}[{index}] must be a JSON object"
            )
        if set(item.keys()) != set(ATTRIBUTE_ENTRY_KEYS):
            raise AttributeGenerationValidationError(
                f"{attribute_type}[{index}] keys must exactly match {list(ATTRIBUTE_ENTRY_KEYS)}"
            )
        target_attribute = _require_non_empty_string_common(
            item, "target_attribute", error_class=AttributeGenerationValidationError
        )
        rationale = _require_non_empty_string_common(
            item, "rationale", error_class=AttributeGenerationValidationError
        )
        normalized_target = re.sub(r"\s+", " ", target_attribute.strip().lower())
        if normalized_target == source_clean.lower():
            raise AttributeGenerationValidationError(
                f"{attribute_type}[{index}].target_attribute must not equal the source concept"
            )
        for banned_word in BANNED_INTENSITY_WORDS:
            if banned_word in normalized_target:
                raise AttributeGenerationValidationError(
                    f"{attribute_type}[{index}].target_attribute contains banned intensity word: '{banned_word}'"
                )
        if normalized_target in seen_target_attributes:
            raise AttributeGenerationValidationError(
                f"duplicate target_attribute: {target_attribute}"
            )
        seen_target_attributes.add(normalized_target)
        validated.append({"target_attribute": target_attribute, "rationale": rationale})
    return validated


def _validate_insufficient_attributes(
    record: Mapping[str, Any],
    attribute_by_type: Mapping[str, list[dict[str, str]]],
) -> list[dict[str, str]]:
    value = record.get("insufficient_attributes")
    if not isinstance(value, list):
        raise AttributeGenerationValidationError(
            "insufficient_attributes must be a JSON array"
        )

    validated: list[dict[str, str]] = []
    seen_types: set[str] = set()
    for index, item in enumerate(value, start=1):
        if not isinstance(item, Mapping):
            raise AttributeGenerationValidationError(
                f"insufficient_attributes[{index}] must be a JSON object"
            )
        if set(item.keys()) != set(INSUFFICIENT_ENTRY_KEYS):
            raise AttributeGenerationValidationError(
                f"insufficient_attributes[{index}] keys must exactly match {list(INSUFFICIENT_ENTRY_KEYS)}"
            )
        attribute_type = _require_non_empty_string_common(
            item, "attribute_type", error_class=AttributeGenerationValidationError
        )
        reason = _require_non_empty_string_common(
            item, "reason", error_class=AttributeGenerationValidationError
        )
        if attribute_type not in ATTRIBUTE_TYPES:
            raise AttributeGenerationValidationError(
                "insufficient_attributes.attribute_type must be one of the attribute schema keys"
            )
        if attribute_type in seen_types:
            raise AttributeGenerationValidationError(
                f"duplicate insufficient attribute_type: {attribute_type}"
            )
        if attribute_by_type[attribute_type]:
            raise AttributeGenerationValidationError(
                f"insufficient_attributes must not include non-empty attribute type: {attribute_type}"
            )
        seen_types.add(attribute_type)
        validated.append({"attribute_type": attribute_type, "reason": reason})

    expected_empty = {
        attribute_type
        for attribute_type in ATTRIBUTE_TYPES
        if not attribute_by_type[attribute_type]
    }
    actual = {item["attribute_type"] for item in validated}
    if actual != expected_empty:
        raise AttributeGenerationValidationError(
            "insufficient_attributes must correspond exactly to empty attribute arrays"
        )
    return validated


def validate_attribute_record(
    record: Mapping[str, Any],
    source_record: Mapping[str, Any],
) -> dict[str, Any]:
    if not isinstance(record, Mapping):
        raise AttributeGenerationValidationError("record must be a JSON object")
    if set(record.keys()) != set(MODEL_SCHEMA_KEYS):
        raise AttributeGenerationValidationError(
            f"schema keys must exactly match {list(MODEL_SCHEMA_KEYS)}"
        )

    concept_id = _required_string(source_record, "concept_id")
    raw_concept = _required_string(source_record, "raw_concept")
    source_clean = clean_source_concept(raw_concept)
    seen_target_attributes: set[str] = set()
    attribute_by_type = {
        attribute_type: _validate_attribute_entries(
            record,
            attribute_type,
            source_clean,
            seen_target_attributes,
        )
        for attribute_type in ATTRIBUTE_TYPES
    }
    insufficient_attributes = _validate_insufficient_attributes(
        record, attribute_by_type
    )

    status = _attribute_edit_entry(source_record).get("status")
    if status == "reject":
        if any(attribute_by_type[attribute_type] for attribute_type in ATTRIBUTE_TYPES):
            raise AttributeGenerationValidationError(
                "reject source records must have empty attribute arrays"
            )
        if {item["attribute_type"] for item in insufficient_attributes} != set(
            ATTRIBUTE_TYPES
        ):
            raise AttributeGenerationValidationError(
                "reject source records must explain all attribute types"
            )

    canonical = {
        "concept_id": concept_id,
        "raw_concept": raw_concept,
        "color": attribute_by_type["color"],
        "material_or_finish": attribute_by_type["material_or_finish"],
        "texture_or_pattern": attribute_by_type["texture_or_pattern"],
        "shape_or_size": attribute_by_type["shape_or_size"],
        "state_or_condition": attribute_by_type["state_or_condition"],
        "insufficient_attributes": insufficient_attributes,
    }
    for key in ("source_image_id", "image_path"):
        value = source_record.get(key)
        if isinstance(value, str) and value.strip():
            canonical[key] = value
    return canonical


def build_reject_attribute_record(source_record: Mapping[str, Any]) -> dict[str, Any]:
    reason = _attribute_edit_entry(source_record).get("reason")
    reason_text = (
        reason
        if isinstance(reason, str) and reason.strip()
        else "The source object is not suitable for attribute editing."
    )
    return {
        "color": [],
        "material_or_finish": [],
        "texture_or_pattern": [],
        "shape_or_size": [],
        "state_or_condition": [],
        "insufficient_attributes": [
            {"attribute_type": attribute_type, "reason": reason_text}
            for attribute_type in ATTRIBUTE_TYPES
        ],
    }


# ---------------------------------------------------------------------------
# Source record reading
# ---------------------------------------------------------------------------


def read_source_records(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise AttributeGenerationError(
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
                raise AttributeGenerationError(
                    f"{path}: source record {index} {key} must be a non-empty string"
                )
        _attribute_edit_entry(record)
    return records


# ---------------------------------------------------------------------------
# Batch processing
# ---------------------------------------------------------------------------

InferOne = Callable[[TypingMapping[str, Any], List[str], Optional[str]], str]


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
    return build_raw_audit_record_base(
        source_record,
        status=status,
        generation_mode=generation_mode,
        attempt_count=attempt_count,
        raw_model_response=raw_model_response,
        parsed_record=parsed_record,
        errors=errors,
        runtime=runtime,
    )


def run_attribute_generation_batch(
    source_records: List[Dict[str, Any]],
    *,
    infer_one: InferOne,
    output_dir: Path,
    runtime: RuntimeConfig,
    retries: int,
    overwrite_output: bool = False,
) -> BatchSummary:
    validate_retries(retries, error_class=AttributeGenerationError)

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
        status = _attribute_edit_entry(source_record).get("status")

        if status == "reject":
            parsed_record = validate_attribute_record(
                build_reject_attribute_record(source_record),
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
                parsed_record = validate_attribute_record(parsed, source_record)
            except AttributeGenerationError as error:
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
