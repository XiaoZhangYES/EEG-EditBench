from __future__ import annotations

from ..prompt_loader import render_prompt

import hashlib
import json
import random
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping as TypingMapping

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
from ..common.concept_names import readable_things_concept_name


CANONICAL_FILENAME = "replacement_generation.jsonl"
RAW_FILENAME = "replacement_generation_raw.jsonl"

LEVELS = ("near", "medium", "far")
MODEL_SCHEMA_KEYS = (
    "near",
    "medium",
    "far",
    "insufficient_levels",
)
CANONICAL_SCHEMA_KEYS = (
    "concept_id",
    "source_image_id",
    "image_path",
    "raw_concept",
    "near",
    "medium",
    "far",
    "insufficient_levels",
)
REPLACEMENT_ENTRY_KEYS = ("concept", "rationale")
INSUFFICIENT_ENTRY_KEYS = ("level", "reason")


# ---------------------------------------------------------------------------
# Exception classes (inherit from pipeline base classes)
# ---------------------------------------------------------------------------


class ReplacementGenerationError(PipelineError):
    """Base exception for replacement-generation failures."""


class ReplacementGenerationParseError(ReplacementGenerationError, PipelineParseError):
    """Raised when a model response cannot be parsed as one JSON object."""


class ReplacementGenerationValidationError(
    ReplacementGenerationError, PipelineValidationError
):
    """Raised when a parsed replacement-generation record violates the schema."""


# ---------------------------------------------------------------------------
# Wrapped common functions (raise ReplacementGenerationError)
# ---------------------------------------------------------------------------


def parse_model_json(text: str) -> dict[str, Any]:
    return _parse_model_json_common(
        text, parse_error_class=ReplacementGenerationParseError
    )


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return pipeline_common.read_jsonl(path, error_class=ReplacementGenerationError)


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
        error_class=ReplacementGenerationError,
    )


# ---------------------------------------------------------------------------
# Stage-specific helpers
# ---------------------------------------------------------------------------


def clean_replacement_concept(raw_concept: str) -> str:
    try:
        return readable_things_concept_name(raw_concept)
    except ValueError as error:
        raise ReplacementGenerationError(str(error)) from error


def build_allowed_replacement_concepts(
    manifest_records: List[Dict[str, Any]],
) -> List[str]:
    allowed: List[str] = []
    seen: set[str] = set()
    for index, record in enumerate(manifest_records, start=1):
        raw_concept = record.get("raw_concept")
        if not isinstance(raw_concept, str) or not raw_concept.strip():
            raise ReplacementGenerationError(
                f"manifest record {index} raw_concept must be a non-empty string"
            )
        concept = clean_replacement_concept(raw_concept)
        if concept not in seen:
            allowed.append(concept)
            seen.add(concept)
    return allowed


def clean_source_concept(source_record: Mapping[str, Any]) -> str:
    raw_concept = source_record.get("raw_concept")
    if not isinstance(raw_concept, str) or not raw_concept.strip():
        raise ReplacementGenerationError(
            "source raw_concept must be a non-empty string"
        )
    return clean_replacement_concept(raw_concept)


def build_allowed_for_source(
    source_record: Mapping[str, Any],
    allowed_concepts: List[str],
    *,
    max_allowed_concepts: int | None = None,
    sampling_seed: int = 42,
) -> List[str]:
    source_concept = clean_source_concept(source_record)
    available = [concept for concept in allowed_concepts if concept != source_concept]
    if max_allowed_concepts is None or len(available) <= max_allowed_concepts:
        return available
    if max_allowed_concepts <= 0:
        raise ReplacementGenerationError(
            "max_allowed_concepts must be positive when provided"
        )

    source_key = pipeline_common.source_record_key(source_record) or source_concept
    digest = hashlib.sha256(f"{sampling_seed}:{source_key}".encode("utf-8")).hexdigest()
    rng = random.Random(int(digest[:16], 16))
    sampled = rng.sample(available, max_allowed_concepts)
    return sorted(sampled)


def _required_string(record: Mapping[str, Any], key: str) -> str:
    return _require_non_empty_string_common(
        record, key, error_class=ReplacementGenerationError
    )


def _semantic_replacement_entry(source_record: Mapping[str, Any]) -> Mapping[str, Any]:
    editability = source_record.get("editability")
    if not isinstance(editability, Mapping):
        raise ReplacementGenerationError("source editability must be a JSON object")
    semantic_replacement = editability.get("semantic_replacement")
    if not isinstance(semantic_replacement, Mapping):
        raise ReplacementGenerationError(
            "source editability.semantic_replacement must be a JSON object"
        )
    return semantic_replacement


def _extract_invalid_concepts(
    response: str | None,
    allowed_concepts: List[str],
) -> List[str]:
    """Extract concept values from a previous model response that are NOT in the allowed list."""
    if not response:
        return []
    allowed_set = set(allowed_concepts)
    invalid: list[str] = []
    seen: set[str] = set()
    try:
        parsed = parse_model_json(response)
    except ReplacementGenerationError:
        return []
    if not isinstance(parsed, dict):
        return []
    for level in LEVELS:
        for item in parsed.get(level, []):
            if isinstance(item, Mapping):
                concept = item.get("concept")
                if (
                    isinstance(concept, str)
                    and concept not in allowed_set
                    and concept not in seen
                ):
                    invalid.append(concept)
                    seen.add(concept)
    return invalid


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------


def build_replacement_generation_prompt(
    source_record: Mapping[str, Any],
    allowed_replacement_concepts: List[str],
    *,
    validation_errors: List[str] | None = None,
    previous_response: str | None = None,
) -> str:
    main_object_description = _required_string(source_record, "main_object_description")
    semantic_description = _required_string(source_record, "semantic_description")
    attribute_description = _required_string(source_record, "attribute_description")
    spatial_description = _required_string(source_record, "spatial_description")
    background_description = _required_string(source_record, "background_description")
    semantic_replacement = _semantic_replacement_entry(source_record)
    semantic_replacement_status = semantic_replacement.get("status")
    semantic_replacement_reason = semantic_replacement.get("reason")
    if semantic_replacement_status not in {"accept", "borderline", "reject"}:
        raise ReplacementGenerationError(
            "semantic_replacement.status must be accept, borderline, or reject"
        )
    if semantic_replacement_status == "accept":
        reason_text = "null"
    elif (
        isinstance(semantic_replacement_reason, str)
        and semantic_replacement_reason.strip()
    ):
        reason_text = semantic_replacement_reason.strip()
    else:
        raise ReplacementGenerationError(
            "semantic_replacement.reason must be present for borderline or reject"
        )

    source_clean = clean_source_concept(source_record)
    allowed_json = json.dumps(
        allowed_replacement_concepts, ensure_ascii=False, indent=2
    )
    validation_feedback = ""
    if validation_errors or previous_response:
        rejected_concepts = _extract_invalid_concepts(
            previous_response, allowed_replacement_concepts
        )
        rejected_block = ""
        if rejected_concepts:
            rejected_block = render_prompt(
                "retry/replacement_rejected_concepts.md",
                rejected_json=json.dumps(
                    rejected_concepts, ensure_ascii=False, indent=2
                ),
            )
        validation_feedback = (
            render_prompt(
                "retry/replacement_target.md",
                errors_json=json.dumps(
                    validation_errors or [], ensure_ascii=False, indent=2
                ),
                previous_response=previous_response.strip()
                if isinstance(previous_response, str)
                else "null",
                rejected_block=rejected_block,
            )
            + "\n\n"
        )

    return render_prompt(
        "target_generation/replacement.md",
        main_object_description=main_object_description,
        semantic_description=semantic_description,
        attribute_description=attribute_description,
        spatial_description=spatial_description,
        background_description=background_description,
        semantic_replacement_status=semantic_replacement_status,
        reason_text=reason_text,
        allowed_json=allowed_json,
        retry_feedback=validation_feedback,
        source_clean=source_clean,
    )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _require_non_empty_string(record: Mapping[str, Any], key: str) -> str:
    return _require_non_empty_string_common(
        record, key, error_class=ReplacementGenerationValidationError
    )


def _validate_replacement_entries(
    record: Mapping[str, Any],
    level: str,
    allowed_set: set[str],
    source_clean: str,
    seen_concepts: set[str],
) -> list[dict[str, str]]:
    value = record.get(level)
    if not isinstance(value, list):
        raise ReplacementGenerationValidationError(f"{level} must be a JSON array")

    validated: list[dict[str, str]] = []
    for index, item in enumerate(value, start=1):
        if not isinstance(item, Mapping):
            raise ReplacementGenerationValidationError(
                f"{level}[{index}] must be a JSON object"
            )
        if set(item.keys()) != set(REPLACEMENT_ENTRY_KEYS):
            raise ReplacementGenerationValidationError(
                f"{level}[{index}] keys must exactly match {list(REPLACEMENT_ENTRY_KEYS)}"
            )
        concept = _require_non_empty_string(item, "concept")
        rationale = _require_non_empty_string(item, "rationale")
        if concept == source_clean:
            raise ReplacementGenerationValidationError(
                f"{level}[{index}].concept '{concept}' must not equal the source concept '{source_clean}'"
            )
        if concept not in allowed_set:
            raise ReplacementGenerationValidationError(
                f"{level}[{index}].concept '{concept}' is NOT in allowed_replacement_concepts. "
                f"You must copy a concept verbatim from the allowed list."
            )
        if concept in seen_concepts:
            raise ReplacementGenerationValidationError(
                f"duplicate replacement concept: '{concept}'"
            )
        seen_concepts.add(concept)
        validated.append({"concept": concept, "rationale": rationale})
    return validated


def _validate_insufficient_levels(
    record: Mapping[str, Any],
    replacement_by_level: Mapping[str, list[dict[str, str]]],
) -> list[dict[str, str]]:
    value = record.get("insufficient_levels")
    if not isinstance(value, list):
        raise ReplacementGenerationValidationError(
            "insufficient_levels must be a JSON array"
        )

    validated: list[dict[str, str]] = []
    seen_levels: set[str] = set()
    for index, item in enumerate(value, start=1):
        if not isinstance(item, Mapping):
            raise ReplacementGenerationValidationError(
                f"insufficient_levels[{index}] must be a JSON object"
            )
        if set(item.keys()) != set(INSUFFICIENT_ENTRY_KEYS):
            raise ReplacementGenerationValidationError(
                f"insufficient_levels[{index}] keys must exactly match {list(INSUFFICIENT_ENTRY_KEYS)}"
            )
        level = _require_non_empty_string(item, "level")
        reason = _require_non_empty_string(item, "reason")
        if level not in LEVELS:
            raise ReplacementGenerationValidationError(
                "insufficient_levels.level must be near, medium, or far"
            )
        if level in seen_levels:
            raise ReplacementGenerationValidationError(
                f"duplicate insufficient level: {level}"
            )
        if replacement_by_level[level]:
            raise ReplacementGenerationValidationError(
                f"insufficient_levels must not include non-empty level: {level}"
            )
        seen_levels.add(level)
        validated.append({"level": level, "reason": reason})

    expected_empty = {level for level in LEVELS if not replacement_by_level[level]}
    actual = {item["level"] for item in validated}
    if actual != expected_empty:
        raise ReplacementGenerationValidationError(
            "insufficient_levels must correspond exactly to empty replacement arrays"
        )
    return validated


def validate_replacement_record(
    record: Mapping[str, Any],
    source_record: Mapping[str, Any],
    allowed_replacement_concepts: List[str],
) -> dict[str, Any]:
    if not isinstance(record, Mapping):
        raise ReplacementGenerationValidationError("record must be a JSON object")
    if set(record.keys()) != set(MODEL_SCHEMA_KEYS):
        raise ReplacementGenerationValidationError(
            f"schema keys must exactly match {list(MODEL_SCHEMA_KEYS)}"
        )

    concept_id = _required_string(source_record, "concept_id")
    raw_concept = _required_string(source_record, "raw_concept")

    allowed_set = set(allowed_replacement_concepts)
    source_clean = clean_source_concept(source_record)
    seen_concepts: set[str] = set()
    replacement_by_level = {
        level: _validate_replacement_entries(
            record, level, allowed_set, source_clean, seen_concepts
        )
        for level in LEVELS
    }
    insufficient_levels = _validate_insufficient_levels(record, replacement_by_level)

    status = _semantic_replacement_entry(source_record).get("status")
    if status == "reject":
        if any(replacement_by_level[level] for level in LEVELS):
            raise ReplacementGenerationValidationError(
                "reject source records must have empty near, medium, and far arrays"
            )
        if {item["level"] for item in insufficient_levels} != set(LEVELS):
            raise ReplacementGenerationValidationError(
                "reject source records must explain all three levels"
            )

    canonical = {
        "concept_id": concept_id,
        "raw_concept": raw_concept,
        "near": replacement_by_level["near"],
        "medium": replacement_by_level["medium"],
        "far": replacement_by_level["far"],
        "insufficient_levels": insufficient_levels,
    }
    for key in ("source_image_id", "image_path"):
        value = source_record.get(key)
        if isinstance(value, str) and value.strip():
            canonical[key] = value
    return canonical


def build_reject_replacement_record(source_record: Mapping[str, Any]) -> dict[str, Any]:
    reason = _semantic_replacement_entry(source_record).get("reason")
    reason_text = (
        reason
        if isinstance(reason, str) and reason.strip()
        else "The source object is not suitable for semantic replacement."
    )
    return {
        "near": [],
        "medium": [],
        "far": [],
        "insufficient_levels": [
            {"level": "near", "reason": reason_text},
            {"level": "medium", "reason": reason_text},
            {"level": "far", "reason": reason_text},
        ],
    }


# ---------------------------------------------------------------------------
# Source record reading
# ---------------------------------------------------------------------------


def read_source_records(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise ReplacementGenerationError(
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
                raise ReplacementGenerationError(
                    f"{path}: source record {index} {key} must be a non-empty string"
                )
        _semantic_replacement_entry(record)
    return records


def read_manifest(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise ReplacementGenerationError(f"manifest path does not exist: {path}")
    records = read_jsonl(path)
    for index, record in enumerate(records, start=1):
        value = record.get("raw_concept")
        if not isinstance(value, str) or not value.strip():
            raise ReplacementGenerationError(
                f"{path}: manifest record {index} raw_concept must be a non-empty string"
            )
    return records


# ---------------------------------------------------------------------------
# Batch processing
# ---------------------------------------------------------------------------

InferOne = Callable[[TypingMapping[str, Any], List[str], List[str], Any], str]


def _build_raw_audit_record(
    source_record: Mapping[str, Any],
    *,
    status: str,
    generation_mode: str,
    attempt_count: int,
    allowed_replacement_concepts: List[str],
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
        extra_fields={
            "allowed_replacement_concepts": list(allowed_replacement_concepts)
        },
    )


def run_replacement_generation_batch(
    source_records: List[Dict[str, Any]],
    *,
    allowed_replacement_concepts: List[str],
    infer_one: InferOne,
    output_dir: Path,
    runtime: RuntimeConfig,
    retries: int,
    overwrite_output: bool = False,
    max_allowed_concepts: int | None = None,
    sampling_seed: int = 42,
) -> BatchSummary:
    validate_retries(retries, error_class=ReplacementGenerationError)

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
        allowed_for_source = build_allowed_for_source(
            source_record,
            allowed_replacement_concepts,
            max_allowed_concepts=max_allowed_concepts,
            sampling_seed=sampling_seed,
        )
        status = _semantic_replacement_entry(source_record).get("status")

        if status == "reject":
            parsed_record = validate_replacement_record(
                build_reject_replacement_record(source_record),
                source_record,
                allowed_for_source,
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
                    allowed_replacement_concepts=allowed_for_source,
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
                previous_response = (
                    raw_model_response if isinstance(raw_model_response, str) else None
                )
                raw_model_response = infer_one(
                    source_record, allowed_for_source, list(errors), previous_response
                )
                parsed = parse_model_json(raw_model_response)
                parsed_record = validate_replacement_record(
                    parsed, source_record, allowed_for_source
                )
            except ReplacementGenerationError as error:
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
                    allowed_replacement_concepts=allowed_for_source,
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
                allowed_replacement_concepts=allowed_for_source,
                raw_model_response=raw_model_response,
                parsed_record=None,
                errors=errors,
                runtime=runtime_payload(runtime, elapsed_seconds),
            ),
        )
        summary.failed += 1

    return summary
