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
from ..common.concept_names import readable_things_concept_name


CANONICAL_FILENAME = "replacement_prompt_generation.jsonl"
RAW_FILENAME = "replacement_prompt_generation_raw.jsonl"
SCHEMA_VERSION = "replacement_prompt_source_only"
CONDITIONING_MODE = "source-only"

LEVELS = ("near", "medium", "far")
EDIT_TYPE = "replacement"
MODEL_SCHEMA_KEYS = ("edit_prompt",)
CANONICAL_SCHEMA_KEYS = (
    "schema_version",
    "concept_id",
    "image_path",
    "raw_concept",
    "edit_type",
    "conditioning_mode",
    "target",
    "edit_prompt",
)
TARGET_KEYS = ("distance_level", "target_concept")
OPTIONAL_TARGET_KEYS = ("target_image_path",)
SOURCE_CONTEXT_KEYS = (
    "concept_id",
    "raw_concept",
    "main_object_description",
    "semantic_description",
    "attribute_description",
    "spatial_description",
    "background_description",
)
TARGET_DESCRIPTION_KEYS = (
    "main_object_description",
    "semantic_description",
    "attribute_description",
)


# ---------------------------------------------------------------------------
# Exception classes
# ---------------------------------------------------------------------------


class ReplacementPromptGenerationError(PipelineError):
    """Base exception for replacement prompt generation failures."""


class ReplacementPromptGenerationParseError(
    ReplacementPromptGenerationError, PipelineParseError
):
    """Raised when a model response cannot be parsed as one JSON object."""


class ReplacementPromptGenerationValidationError(
    ReplacementPromptGenerationError, PipelineValidationError
):
    """Raised when a replacement prompt generation record violates the schema."""


# ---------------------------------------------------------------------------
# Wrapped common functions
# ---------------------------------------------------------------------------


def parse_model_json(text: str) -> Dict[str, Any]:
    return _parse_model_json_common(
        text, parse_error_class=ReplacementPromptGenerationParseError
    )


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return pipeline_common.read_jsonl(
        path, error_class=ReplacementPromptGenerationError
    )


# ---------------------------------------------------------------------------
# Stage-specific helpers
# ---------------------------------------------------------------------------


def clean_replacement_concept(raw_concept: str) -> str:
    try:
        return readable_things_concept_name(raw_concept)
    except ValueError as error:
        raise ReplacementPromptGenerationError(str(error)) from error


def _required_string(record: Mapping[str, Any], key: str) -> str:
    return _require_non_empty_string_common(
        record, key, error_class=ReplacementPromptGenerationError
    )


def _required_validation_string(record: Mapping[str, Any], key: str) -> str:
    return _require_non_empty_string_common(
        record, key, error_class=ReplacementPromptGenerationValidationError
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


def _source_prompt_payload(record: Mapping[str, Any]) -> Dict[str, str]:
    return {
        "source_concept": clean_replacement_concept(
            _required_string(record, "raw_concept")
        ),
        "background_description": _required_string(record, "background_description"),
    }


def _target_prompt_payload(
    record: Mapping[str, Any], *, target_concept: str
) -> Dict[str, str]:
    description_parts = [
        _required_string(record, key) for key in TARGET_DESCRIPTION_KEYS
    ]
    return {
        "target_concept": target_concept,
        "target_description": " ".join(description_parts),
    }


def _build_source_index(
    source_records: List[Dict[str, Any]],
) -> Tuple[
    Dict[str, Dict[str, Any]],
    Dict[str, List[Dict[str, Any]]],
    Dict[str, Dict[str, Any]],
]:
    by_key: Dict[str, Dict[str, Any]] = {}
    by_concept_id: Dict[str, List[Dict[str, Any]]] = {}
    by_clean: Dict[str, Dict[str, Any]] = {}
    for record in source_records:
        concept_id = _required_string(record, "concept_id")
        raw_concept = _required_string(record, "raw_concept")
        for key in SOURCE_CONTEXT_KEYS[2:]:
            _required_string(record, key)
        source_key = pipeline_common.source_record_key(record)
        if source_key is None:
            raise ReplacementPromptGenerationError(
                "source record must include concept_id or source_image_id"
            )
        if source_key in by_key:
            raise ReplacementPromptGenerationError(
                f"duplicate source key: {source_key}"
            )
        if source_key == concept_id and concept_id in by_concept_id:
            raise ReplacementPromptGenerationError(
                f"duplicate source concept_id: {concept_id}"
            )
        by_key[source_key] = record
        by_concept_id.setdefault(concept_id, []).append(record)
        by_clean.setdefault(clean_replacement_concept(raw_concept), record)
    return by_key, by_concept_id, by_clean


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
            raise ReplacementPromptGenerationError(
                "manifest record must include concept_id or source_image_id"
            )
        if source_key in by_key:
            raise ReplacementPromptGenerationError(
                f"duplicate manifest source key: {source_key}"
            )
        if source_key == concept_id and concept_id in by_concept_id:
            raise ReplacementPromptGenerationError(
                f"duplicate manifest concept_id: {concept_id}"
            )
        by_key[source_key] = image_path
        by_concept_id.setdefault(concept_id, []).append(image_path)
        by_clean.setdefault(clean_replacement_concept(raw_concept), image_path)
    return by_key, by_concept_id, by_clean


def _find_source_record(
    replacement_record: Mapping[str, Any],
    source_by_key: Mapping[str, Dict[str, Any]],
    source_by_concept_id: Mapping[str, List[Dict[str, Any]]],
) -> Dict[str, Any]:
    source_image_id = replacement_record.get("source_image_id")
    if isinstance(source_image_id, str) and source_image_id.strip():
        source_record = source_by_key.get(source_image_id)
        if source_record is None:
            raise ReplacementPromptGenerationError(
                f"missing source-understanding record for source_image_id: {source_image_id}"
            )
        return source_record

    concept_id = _required_string(replacement_record, "concept_id")
    concept_matches = source_by_concept_id.get(concept_id, [])
    if not concept_matches:
        raise ReplacementPromptGenerationError(
            f"missing source-understanding record for concept_id: {concept_id}"
        )
    if len(concept_matches) > 1:
        raise ReplacementPromptGenerationError(
            f"ambiguous source concept_id: {concept_id}; use source_image_id"
        )
    return concept_matches[0]


def _resolve_image_path(
    replacement_record: Mapping[str, Any],
    source_record: Mapping[str, Any],
    image_path_by_key: Mapping[str, str],
    image_paths_by_concept_id: Mapping[str, List[str]],
    image_path_by_clean: Mapping[str, str],
) -> str:
    replacement_image_path = replacement_record.get("image_path")
    if isinstance(replacement_image_path, str) and replacement_image_path.strip():
        return replacement_image_path

    source_key = pipeline_common.source_record_key(replacement_record)
    if source_key is not None and source_key in image_path_by_key:
        return image_path_by_key[source_key]

    source_record_key = pipeline_common.source_record_key(source_record)
    if source_record_key is not None and source_record_key in image_path_by_key:
        return image_path_by_key[source_record_key]

    concept_id = _required_string(replacement_record, "concept_id")
    concept_matches = image_paths_by_concept_id.get(concept_id, [])
    if len(concept_matches) == 1:
        return concept_matches[0]
    if len(concept_matches) > 1:
        raise ReplacementPromptGenerationError(
            f"ambiguous manifest concept_id: {concept_id}; use source_image_id"
        )

    raw_concept = _required_string(replacement_record, "raw_concept")
    source_image_path = image_path_by_clean.get(clean_replacement_concept(raw_concept))
    if source_image_path is None:
        raise ReplacementPromptGenerationError(
            f"missing source image_path for concept_id: {concept_id}"
        )
    return source_image_path


# ---------------------------------------------------------------------------
# Job building
# ---------------------------------------------------------------------------


def build_replacement_prompt_jobs(
    *,
    source_records: List[Dict[str, Any]],
    replacement_records: List[Dict[str, Any]],
    manifest_records: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    source_by_key, source_by_concept_id, source_by_clean = _build_source_index(
        source_records
    )
    image_path_by_key, image_paths_by_concept_id, image_path_by_clean = (
        _build_manifest_indexes(manifest_records)
    )

    jobs: List[Dict[str, Any]] = []
    for replacement_record in replacement_records:
        concept_id = _required_string(replacement_record, "concept_id")
        raw_concept = _required_string(replacement_record, "raw_concept")
        source_record = _find_source_record(
            replacement_record, source_by_key, source_by_concept_id
        )
        source_image_path = _resolve_image_path(
            replacement_record,
            source_record,
            image_path_by_key,
            image_paths_by_concept_id,
            image_path_by_clean,
        )
        source_image_id = replacement_record.get("source_image_id")
        if not (isinstance(source_image_id, str) and source_image_id.strip()):
            source_image_id = source_record.get("source_image_id")

        for level in LEVELS:
            entries = replacement_record.get(level)
            if not isinstance(entries, list):
                raise ReplacementPromptGenerationError(f"{level} must be a JSON array")
            for index, item in enumerate(entries, start=1):
                if not isinstance(item, Mapping):
                    raise ReplacementPromptGenerationError(
                        f"{level}[{index}] must be a JSON object"
                    )
                target_concept = _required_string(item, "concept")
                target_record = source_by_clean.get(target_concept)
                if target_record is None:
                    raise ReplacementPromptGenerationError(
                        f"missing target source-understanding record for target concept: {target_concept}"
                    )
                target = {
                    "distance_level": level,
                    "target_concept": target_concept,
                }
                target_image_path = item.get("target_image_path")
                if target_image_path is not None:
                    if (
                        not isinstance(target_image_path, str)
                        or not target_image_path.strip()
                    ):
                        raise ReplacementPromptGenerationError(
                            f"{level}[{index}].target_image_path must be a non-empty string when present"
                        )
                    target["target_image_path"] = target_image_path
                job = {
                    "concept_id": concept_id,
                    "image_path": source_image_path,
                    "raw_concept": raw_concept,
                    "edit_type": EDIT_TYPE,
                    "target": target,
                    "source_record": source_record,
                    "target_record": target_record,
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


def build_replacement_prompt_generation_prompt(
    prompt_job: Mapping[str, Any],
    *,
    validation_errors: List[str] | None = None,
    previous_response: Optional[str] = None,
) -> str:
    target = prompt_job.get("target")
    if not isinstance(target, Mapping):
        raise ReplacementPromptGenerationError(
            "prompt job target must be a JSON object"
        )
    target_concept = _required_string(target, "target_concept")
    source_record = prompt_job.get("source_record")
    target_record = prompt_job.get("target_record")
    if not isinstance(source_record, Mapping):
        raise ReplacementPromptGenerationError(
            "prompt job source_record must be a JSON object"
        )
    if not isinstance(target_record, Mapping):
        raise ReplacementPromptGenerationError(
            "prompt job target_record must be a JSON object"
        )

    source_json = json.dumps(
        _source_context_payload(
            source_record, image_path=_required_string(prompt_job, "image_path")
        ),
        ensure_ascii=False,
        indent=2,
    )
    target_json = json.dumps(
        _target_prompt_payload(target_record, target_concept=target_concept),
        ensure_ascii=False,
        indent=2,
    )
    return render_prompt(
        "edit_prompt_generation/replacement.md",
        source_json=source_json,
        target_json=target_json,
        source_concept=_required_string(source_record, "raw_concept").replace("_", " "),
        target_concept=target_concept,
        retry_feedback=_format_retry_feedback(validation_errors, previous_response),
    )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _validate_target(target: Any) -> Dict[str, str]:
    if not isinstance(target, Mapping):
        raise ReplacementPromptGenerationValidationError("target must be a JSON object")
    required_keys = set(TARGET_KEYS)
    allowed_keys = required_keys | set(OPTIONAL_TARGET_KEYS)
    actual_keys = set(target.keys())
    if not required_keys.issubset(actual_keys) or not actual_keys.issubset(
        allowed_keys
    ):
        raise ReplacementPromptGenerationValidationError(
            f"target keys must include {list(TARGET_KEYS)} and may include {list(OPTIONAL_TARGET_KEYS)}"
        )
    validated = {key: _required_validation_string(target, key) for key in TARGET_KEYS}
    target_image_path = target.get("target_image_path")
    if target_image_path is not None:
        validated["target_image_path"] = _required_validation_string(
            target, "target_image_path"
        )
    return validated


def validate_replacement_prompt_record(
    record: Mapping[str, Any],
    prompt_job: Mapping[str, Any],
) -> Dict[str, Any]:
    if not isinstance(record, Mapping):
        raise ReplacementPromptGenerationValidationError("record must be a JSON object")
    if set(record.keys()) != set(MODEL_SCHEMA_KEYS):
        raise ReplacementPromptGenerationValidationError(
            f"schema keys must exactly match {list(MODEL_SCHEMA_KEYS)}"
        )

    edit_prompt = _required_validation_string(record, "edit_prompt")
    target = _validate_target(prompt_job.get("target"))
    canonical = {
        "schema_version": SCHEMA_VERSION,
        "concept_id": _required_validation_string(prompt_job, "concept_id"),
        "image_path": _required_validation_string(prompt_job, "image_path"),
        "raw_concept": _required_validation_string(prompt_job, "raw_concept"),
        "edit_type": EDIT_TYPE,
        "conditioning_mode": CONDITIONING_MODE,
        "target": target,
        "edit_prompt": edit_prompt,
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
        raise ReplacementPromptGenerationError(
            f"source understanding path does not exist: {path}"
        )
    records = read_jsonl(path)
    _build_source_index(records)
    return records


def read_replacement_records(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise ReplacementPromptGenerationError(
            f"replacement generation path does not exist: {path}"
        )
    records = read_jsonl(path)
    for index, record in enumerate(records, start=1):
        _required_string(record, "concept_id")
        _required_string(record, "raw_concept")
        for level in LEVELS:
            if not isinstance(record.get(level), list):
                raise ReplacementPromptGenerationError(
                    f"{path}: replacement record {index} {level} must be a JSON array"
                )
    return records


def read_manifest(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise ReplacementPromptGenerationError(f"manifest path does not exist: {path}")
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
        raise ReplacementPromptGenerationError("target must be a JSON object")
    return (
        pipeline_common.source_record_key(record)
        or _required_string(record, "concept_id"),
        _required_string(target, "distance_level"),
        _required_string(target, "target_concept"),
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
        raise ReplacementPromptGenerationError("limit must be non-negative")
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


# Public alias for batch_runner_utils compatibility.
build_raw_audit_record = _build_raw_audit_record

# Alias for batch_runner_utils compatibility (uses pipeline_common.runtime_payload).
_runtime_payload = runtime_payload


def run_replacement_prompt_generation_batch(
    prompt_jobs: List[Dict[str, Any]],
    *,
    infer_one: InferOne,
    output_dir: Path,
    runtime: RuntimeConfig,
    retries: int,
    overwrite_output: bool = False,
) -> BatchSummary:
    validate_retries(retries, error_class=ReplacementPromptGenerationError)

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
                parsed_record = validate_replacement_prompt_record(parsed, prompt_job)
            except ReplacementPromptGenerationError as error:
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
