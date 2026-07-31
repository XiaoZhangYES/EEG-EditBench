from __future__ import annotations

from ..prompt_loader import render_prompt

import json
import re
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


CANONICAL_FILENAME = "attribute_prompt_generation.jsonl"
RAW_FILENAME = "attribute_prompt_generation_raw.jsonl"

ATTRIBUTE_TYPES = (
    "color",
    "material_or_finish",
    "texture_or_pattern",
    "shape_or_size",
    "state_or_condition",
)
EDIT_TYPE = "attribute"
MODEL_SCHEMA_KEYS = ("edit_prompt",)
TARGET_KEYS = ("attribute_type", "target_attribute")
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
# Exception classes
# ---------------------------------------------------------------------------


class AttributePromptGenerationError(PipelineError):
    """Base exception for attribute prompt generation failures."""


class AttributePromptGenerationParseError(
    AttributePromptGenerationError, PipelineParseError
):
    """Raised when a model response cannot be parsed as one JSON object."""


class AttributePromptGenerationValidationError(
    AttributePromptGenerationError, PipelineValidationError
):
    """Raised when an attribute prompt generation record violates the schema."""


# ---------------------------------------------------------------------------
# Wrapped common functions
# ---------------------------------------------------------------------------


def parse_model_json(text: str) -> Dict[str, Any]:
    return _parse_model_json_common(
        text, parse_error_class=AttributePromptGenerationParseError
    )


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return pipeline_common.read_jsonl(path, error_class=AttributePromptGenerationError)


# ---------------------------------------------------------------------------
# Stage-specific helpers
# ---------------------------------------------------------------------------


def clean_source_concept(raw_concept: str) -> str:
    if not isinstance(raw_concept, str) or not raw_concept.strip():
        raise AttributePromptGenerationError("raw_concept must be a non-empty string")
    cleaned = raw_concept.strip().replace("_", " ")
    cleaned = re.sub(r"\d+$", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        raise AttributePromptGenerationError("cleaned concept is empty")
    return cleaned


def _required_string(record: Mapping[str, Any], key: str) -> str:
    return _require_non_empty_string_common(
        record, key, error_class=AttributePromptGenerationError
    )


def _required_validation_string(record: Mapping[str, Any], key: str) -> str:
    return _require_non_empty_string_common(
        record, key, error_class=AttributePromptGenerationValidationError
    )


def _source_context_payload(
    record: Mapping[str, Any], *, image_path: Optional[str] = None
) -> Dict[str, str]:
    payload = {key: _required_string(record, key) for key in SOURCE_CONTEXT_KEYS}
    source_image_id = record.get("source_image_id")
    if isinstance(source_image_id, str) and source_image_id.strip():
        payload["source_image_id"] = source_image_id
    if image_path is not None:
        payload["image_path"] = image_path
    return payload


def _build_source_index(
    source_records: List[Dict[str, Any]],
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    by_key: Dict[str, Dict[str, Any]] = {}
    by_concept_id: Dict[str, List[Dict[str, Any]]] = {}
    for record in source_records:
        concept_id = _required_string(record, "concept_id")
        _required_string(record, "raw_concept")
        for key in SOURCE_CONTEXT_KEYS[2:]:
            _required_string(record, key)
        source_key = pipeline_common.source_record_key(record)
        if source_key is None:
            raise AttributePromptGenerationError(
                "source record must include concept_id or source_image_id"
            )
        if source_key in by_key:
            raise AttributePromptGenerationError(f"duplicate source key: {source_key}")
        if source_key == concept_id and concept_id in by_concept_id:
            raise AttributePromptGenerationError(
                f"duplicate source concept_id: {concept_id}"
            )
        by_key[source_key] = record
        by_concept_id.setdefault(concept_id, []).append(record)
    return by_key, by_concept_id


def _build_manifest_indexes(
    manifest_records: List[Dict[str, Any]],
) -> Tuple[Dict[str, str], Dict[str, List[str]], Dict[str, str]]:
    by_key: Dict[str, str] = {}
    by_concept_id: Dict[str, List[str]] = {}
    by_clean: Dict[str, str] = {}
    for record in manifest_records:
        concept_id = _required_string(record, "concept_id")
        raw_concept = _required_string(record, "raw_concept")
        image_path = _required_string(record, "image_path")
        source_key = pipeline_common.source_record_key(record)
        if source_key is None:
            raise AttributePromptGenerationError(
                "manifest record must include concept_id or source_image_id"
            )
        if source_key in by_key:
            raise AttributePromptGenerationError(
                f"duplicate manifest source key: {source_key}"
            )
        if source_key == concept_id and concept_id in by_concept_id:
            raise AttributePromptGenerationError(
                f"duplicate manifest concept_id: {concept_id}"
            )
        by_key[source_key] = image_path
        by_concept_id.setdefault(concept_id, []).append(image_path)
        by_clean.setdefault(clean_source_concept(raw_concept), image_path)
    return by_key, by_concept_id, by_clean


def _find_source_record(
    attribute_record: Mapping[str, Any],
    source_by_key: Mapping[str, Dict[str, Any]],
    source_by_concept_id: Mapping[str, List[Dict[str, Any]]],
) -> Dict[str, Any]:
    source_image_id = attribute_record.get("source_image_id")
    if isinstance(source_image_id, str) and source_image_id.strip():
        source_record = source_by_key.get(source_image_id)
        if source_record is None:
            raise AttributePromptGenerationError(
                f"missing source-understanding record for source_image_id: {source_image_id}"
            )
        return source_record

    concept_id = _required_string(attribute_record, "concept_id")
    concept_matches = source_by_concept_id.get(concept_id, [])
    if not concept_matches:
        raise AttributePromptGenerationError(
            f"missing source-understanding record for concept_id: {concept_id}"
        )
    if len(concept_matches) > 1:
        raise AttributePromptGenerationError(
            f"ambiguous source concept_id: {concept_id}; use source_image_id"
        )
    return concept_matches[0]


def _resolve_image_path(
    attribute_record: Mapping[str, Any],
    source_record: Mapping[str, Any],
    image_path_by_key: Mapping[str, str],
    image_paths_by_concept_id: Mapping[str, List[str]],
    image_path_by_clean: Mapping[str, str],
) -> str:
    attribute_image_path = attribute_record.get("image_path")
    if isinstance(attribute_image_path, str) and attribute_image_path.strip():
        return attribute_image_path

    source_key = pipeline_common.source_record_key(attribute_record)
    if source_key is not None and source_key in image_path_by_key:
        return image_path_by_key[source_key]

    source_record_key = pipeline_common.source_record_key(source_record)
    if source_record_key is not None and source_record_key in image_path_by_key:
        return image_path_by_key[source_record_key]

    concept_id = _required_string(attribute_record, "concept_id")
    concept_matches = image_paths_by_concept_id.get(concept_id, [])
    if len(concept_matches) == 1:
        return concept_matches[0]
    if len(concept_matches) > 1:
        raise AttributePromptGenerationError(
            f"ambiguous manifest concept_id: {concept_id}; use source_image_id"
        )

    raw_concept = _required_string(attribute_record, "raw_concept")
    source_image_path = image_path_by_clean.get(clean_source_concept(raw_concept))
    if source_image_path is None:
        raise AttributePromptGenerationError(
            f"missing source image_path for concept_id: {concept_id}"
        )
    return source_image_path


# ---------------------------------------------------------------------------
# Job building
# ---------------------------------------------------------------------------


def build_attribute_prompt_jobs(
    *,
    source_records: List[Dict[str, Any]],
    attribute_records: List[Dict[str, Any]],
    manifest_records: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    source_by_key, source_by_concept_id = _build_source_index(source_records)
    image_path_by_key, image_paths_by_concept_id, image_path_by_clean = (
        _build_manifest_indexes(manifest_records)
    )

    jobs: List[Dict[str, Any]] = []
    for attribute_record in attribute_records:
        concept_id = _required_string(attribute_record, "concept_id")
        raw_concept = _required_string(attribute_record, "raw_concept")
        source_record = _find_source_record(
            attribute_record, source_by_key, source_by_concept_id
        )
        source_image_path = _resolve_image_path(
            attribute_record,
            source_record,
            image_path_by_key,
            image_paths_by_concept_id,
            image_path_by_clean,
        )
        source_image_id = attribute_record.get("source_image_id")
        if not (isinstance(source_image_id, str) and source_image_id.strip()):
            source_image_id = source_record.get("source_image_id")

        for attribute_type in ATTRIBUTE_TYPES:
            entries = attribute_record.get(attribute_type)
            if not isinstance(entries, list):
                raise AttributePromptGenerationError(
                    f"{attribute_type} must be a JSON array"
                )
            for index, item in enumerate(entries, start=1):
                if not isinstance(item, Mapping):
                    raise AttributePromptGenerationError(
                        f"{attribute_type}[{index}] must be a JSON object"
                    )
                target_attribute = _required_string(item, "target_attribute")
                job = {
                    "concept_id": concept_id,
                    "image_path": source_image_path,
                    "raw_concept": raw_concept,
                    "edit_type": EDIT_TYPE,
                    "target": {
                        "attribute_type": attribute_type,
                        "target_attribute": target_attribute,
                    },
                    "source_record": source_record,
                }
                if isinstance(source_image_id, str) and source_image_id.strip():
                    job["source_image_id"] = source_image_id
                jobs.append(job)
    return jobs


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------


def _format_retry_feedback(
    validation_errors: List[str] | None, previous_response: Optional[str]
) -> str:
    if not validation_errors and previous_response is None:
        return ""
    return (
        render_prompt(
            "retry/edit_prompt.md",
            errors_json=json.dumps(
                validation_errors or [], ensure_ascii=False, indent=2
            ),
            previous_response=previous_response
            if isinstance(previous_response, str)
            else "null",
        )
        + "\n\n"
    )


def build_attribute_prompt_generation_prompt(
    prompt_job: Mapping[str, Any],
    *,
    validation_errors: List[str] | None = None,
    previous_response: Optional[str] = None,
) -> str:
    target = prompt_job.get("target")
    if not isinstance(target, Mapping):
        raise AttributePromptGenerationError("prompt job target must be a JSON object")
    attribute_type = _required_string(target, "attribute_type")
    target_attribute = _required_string(target, "target_attribute")
    source_record = prompt_job.get("source_record")
    if not isinstance(source_record, Mapping):
        raise AttributePromptGenerationError(
            "prompt job source_record must be a JSON object"
        )
    source_concept = clean_source_concept(_required_string(prompt_job, "raw_concept"))
    source_json = json.dumps(
        _source_context_payload(
            source_record, image_path=_required_string(prompt_job, "image_path")
        ),
        ensure_ascii=False,
        indent=2,
    )
    return render_prompt(
        "edit_prompt_generation/attribute.md",
        source_json=source_json,
        attribute_type=attribute_type,
        target_attribute=target_attribute,
        source_concept=source_concept,
        retry_feedback=_format_retry_feedback(validation_errors, previous_response),
    )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _validate_target(target: Any) -> Dict[str, str]:
    if not isinstance(target, Mapping):
        raise AttributePromptGenerationValidationError("target must be a JSON object")
    if set(target.keys()) != set(TARGET_KEYS):
        raise AttributePromptGenerationValidationError(
            f"target keys must exactly match {list(TARGET_KEYS)}"
        )
    attribute_type = _required_validation_string(target, "attribute_type")
    if attribute_type not in ATTRIBUTE_TYPES:
        raise AttributePromptGenerationValidationError(
            "target.attribute_type is invalid"
        )
    return {
        "attribute_type": attribute_type,
        "target_attribute": _required_validation_string(target, "target_attribute"),
    }


def validate_attribute_prompt_record(
    record: Mapping[str, Any], prompt_job: Mapping[str, Any]
) -> Dict[str, Any]:
    if not isinstance(record, Mapping):
        raise AttributePromptGenerationValidationError("record must be a JSON object")
    if set(record.keys()) != set(MODEL_SCHEMA_KEYS):
        raise AttributePromptGenerationValidationError(
            f"schema keys must exactly match {list(MODEL_SCHEMA_KEYS)}"
        )
    canonical = {
        "concept_id": _required_validation_string(prompt_job, "concept_id"),
        "image_path": _required_validation_string(prompt_job, "image_path"),
        "raw_concept": _required_validation_string(prompt_job, "raw_concept"),
        "edit_type": EDIT_TYPE,
        "target": _validate_target(prompt_job.get("target")),
        "edit_prompt": _required_validation_string(record, "edit_prompt"),
    }
    source_image_id = prompt_job.get("source_image_id")
    if isinstance(source_image_id, str) and source_image_id.strip():
        canonical["source_image_id"] = source_image_id
    return canonical


# ---------------------------------------------------------------------------
# Record reading
# ---------------------------------------------------------------------------


def read_source_records(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise AttributePromptGenerationError(
            f"source understanding path does not exist: {path}"
        )
    records = read_jsonl(path)
    _build_source_index(records)
    return records


def read_attribute_records(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise AttributePromptGenerationError(
            f"attribute generation path does not exist: {path}"
        )
    records = read_jsonl(path)
    for index, record in enumerate(records, start=1):
        _required_string(record, "concept_id")
        _required_string(record, "raw_concept")
        for attribute_type in ATTRIBUTE_TYPES:
            if not isinstance(record.get(attribute_type), list):
                raise AttributePromptGenerationError(
                    f"{path}: attribute record {index} {attribute_type} must be a JSON array"
                )
    return records


def read_manifest(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise AttributePromptGenerationError(f"manifest path does not exist: {path}")
    records = read_jsonl(path)
    _build_manifest_indexes(records)
    return records


# ---------------------------------------------------------------------------
# Prompt key / resume helpers
# ---------------------------------------------------------------------------

PromptKey = Tuple[str, str, str]


def _prompt_key_from_record(record: Mapping[str, Any]) -> PromptKey:
    target = record.get("target")
    if not isinstance(target, Mapping):
        raise AttributePromptGenerationError("target must be a JSON object")
    return (
        pipeline_common.source_record_key(record)
        or _required_string(record, "concept_id"),
        _required_string(target, "attribute_type"),
        _required_string(target, "target_attribute"),
    )


def read_successful_prompt_keys(canonical_path: Path) -> set:
    return {_prompt_key_from_record(record) for record in read_jsonl(canonical_path)}


def prepare_prompt_jobs(
    prompt_jobs: List[Dict[str, Any]],
    canonical_path: Path,
    *,
    force: bool,
    limit: Optional[int],
) -> Tuple[List[Dict[str, Any]], int]:
    if limit is not None and limit < 0:
        raise AttributePromptGenerationError("limit must be non-negative")
    successful_keys = set() if force else read_successful_prompt_keys(canonical_path)
    pending: List[Dict[str, Any]] = []
    skipped = 0
    for job in prompt_jobs:
        if _prompt_key_from_record(job) in successful_keys:
            skipped += 1
            continue
        pending.append(job)
    if limit is not None:
        pending = pending[:limit]
    return pending, skipped


# ---------------------------------------------------------------------------
# Batch processing
# ---------------------------------------------------------------------------

InferOne = Callable[[TypingMapping[str, Any], List[str], Optional[str]], str]


def _build_raw_audit_record(
    prompt_job: Mapping[str, Any],
    *,
    status: str,
    generation_mode: str,
    attempt_count: int,
    raw_model_response: Any,
    parsed_record: Optional[Mapping[str, Any]],
    errors: List[str],
    runtime: Mapping[str, Any],
) -> Dict[str, Any]:
    return build_raw_audit_record_base(
        prompt_job,
        status=status,
        generation_mode=generation_mode,
        attempt_count=attempt_count,
        raw_model_response=raw_model_response,
        parsed_record=parsed_record,
        errors=errors,
        runtime=runtime,
        extra_fields={
            "edit_type": EDIT_TYPE,
            "target": dict(prompt_job.get("target", {}))
            if isinstance(prompt_job.get("target"), Mapping)
            else None,
        },
    )


def run_attribute_prompt_generation_batch(
    prompt_jobs: List[Dict[str, Any]],
    *,
    infer_one: InferOne,
    output_dir: Path,
    runtime: RuntimeConfig,
    retries: int,
    overwrite_output: bool = False,
) -> BatchSummary:
    validate_retries(retries, error_class=AttributePromptGenerationError)
    jobs = list(prompt_jobs)
    summary = BatchSummary(total=len(jobs))
    canonical_path = output_dir / CANONICAL_FILENAME
    raw_path = output_dir / RAW_FILENAME
    if overwrite_output:
        for path in (canonical_path, raw_path):
            if path.exists():
                path.unlink()

    for prompt_job in jobs:
        summary.processed += 1
        started_at = time.monotonic()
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
                    prompt_job, list(errors), previous_response
                )
                parsed = parse_model_json(raw_model_response)
                parsed_record = validate_attribute_prompt_record(parsed, prompt_job)
            except AttributePromptGenerationError as error:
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
                    prompt_job,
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
                prompt_job,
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
