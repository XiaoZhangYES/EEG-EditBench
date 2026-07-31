"""Shared infrastructure for all object-edit pipeline stages.

This module extracts the common code duplicated across the 9 core files:
exception base classes, JSON/JSONL helpers, data structures, and the generic
batch-processing loop.  Each stage core file keeps its own stage-specific
exception subclasses (inheriting from the bases defined here), prompt builders,
and validation logic.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


# ---------------------------------------------------------------------------
# Exception base classes
# ---------------------------------------------------------------------------


class PipelineError(Exception):
    """Base exception for all pipeline failures."""


class PipelineParseError(PipelineError):
    """Raised when a model response cannot be parsed as one JSON object."""


class PipelineValidationError(PipelineError):
    """Raised when a parsed record violates the schema."""


# ---------------------------------------------------------------------------
# JSON / JSONL helpers
# ---------------------------------------------------------------------------


def strip_json_fence(text: str) -> str:
    """Remove an optional Markdown code fence around a JSON response."""
    stripped = text.strip()
    if not stripped.startswith("```") or not stripped.endswith("```"):
        return stripped
    lines = stripped.splitlines()
    if len(lines) < 2:
        return stripped
    first_line = lines[0].strip().lower()
    if first_line not in {"```", "```json"}:
        return stripped
    if lines[-1].strip() != "```":
        return stripped
    return "\n".join(lines[1:-1]).strip()


def parse_model_json(
    text: str,
    *,
    parse_error_class: type = PipelineParseError,
) -> dict[str, Any]:
    """Parse a plain, fenced, or JSON-containing model response.

    *parse_error_class* is the exception type raised on failure.  Stage files
    pass their own ``*ParseError`` subclass so existing ``except`` clauses keep
    working unchanged.
    """
    if not isinstance(text, str) or not text.strip():
        raise parse_error_class("model response is empty")

    stripped = strip_json_fence(text)
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as initial_error:
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise parse_error_class(
                "model response is not valid JSON"
            ) from initial_error
        try:
            parsed = json.loads(stripped[start : end + 1])
        except json.JSONDecodeError as fallback_error:
            raise parse_error_class(
                "model response is not valid JSON"
            ) from fallback_error

    if not isinstance(parsed, dict):
        raise parse_error_class("model response JSON must be an object")
    return parsed


def require_non_empty_string(
    record: Mapping[str, Any],
    key: str,
    *,
    error_class: type = PipelineValidationError,
) -> str:
    """Return *record[key]* as a stripped string, or raise *error_class*."""
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise error_class(f"{key} must be a non-empty string")
    return value


def read_jsonl(
    path: Path,
    *,
    error_class: type = PipelineError,
) -> List[Dict[str, Any]]:
    """Read a UTF-8 JSONL file as a list of JSON objects."""
    if not path.exists():
        return []
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError as error:
                raise error_class(
                    f"{path}:{line_number}: invalid JSON: {error.msg}"
                ) from error
            if not isinstance(parsed, dict):
                raise error_class(f"{path}:{line_number}: JSONL line must be an object")
            records.append(parsed)
    return records


def append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    """Append one compact JSON object to a UTF-8 JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(dict(payload), ensure_ascii=False, separators=(",", ":"))
        )
        handle.write("\n")
        handle.flush()


def write_jsonl(path: Path, records: List[Mapping[str, Any]]) -> None:
    """Write a list of records to a JSONL file, overwriting if it exists."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(
                json.dumps(dict(record), ensure_ascii=False, separators=(",", ":"))
            )
            handle.write("\n")


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RuntimeConfig:
    """Common runtime metadata stored in raw audit records."""

    backend: str
    model: str
    gpus: List[int]
    max_new_tokens: int
    max_tiles: Optional[int] = None


@dataclass
class BatchSummary:
    """Counts returned by ``run_batch``."""

    total: int = 0
    processed: int = 0
    succeeded: int = 0
    failed: int = 0
    skipped: int = 0


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def validate_retries(
    retries: int,
    *,
    error_class: type = PipelineError,
) -> None:
    if retries < 0:
        raise error_class("retries must be non-negative")


def source_record_key(record: Mapping[str, Any]) -> str | None:
    """Return the resumable source key for a record.

    Image-level train records are keyed by ``source_image_id``.  Legacy
    concept-level records continue to use ``concept_id``.
    """
    source_image_id = record.get("source_image_id")
    if isinstance(source_image_id, str) and source_image_id.strip():
        return source_image_id
    concept_id = record.get("concept_id")
    if isinstance(concept_id, str) and concept_id.strip():
        return concept_id
    return None


# ---------------------------------------------------------------------------
# Audit record helpers
# ---------------------------------------------------------------------------


def runtime_payload(runtime: RuntimeConfig, elapsed_seconds: float) -> Dict[str, Any]:
    """Build the ``runtime`` sub-dict stored in raw audit records."""
    result: Dict[str, Any] = {
        "backend": runtime.backend,
        "model": runtime.model,
        "gpus": list(runtime.gpus),
        "max_new_tokens": runtime.max_new_tokens,
        "elapsed_seconds": round(elapsed_seconds, 6),
    }
    if runtime.max_tiles is not None:
        result["max_tiles"] = runtime.max_tiles
    return result


def build_raw_audit_record_base(
    source_record: Mapping[str, Any],
    *,
    status: str,
    generation_mode: str,
    attempt_count: int,
    raw_model_response: Any,
    parsed_record: Mapping[str, Any] | None,
    errors: List[str],
    runtime: Mapping[str, Any],
    extra_fields: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a raw audit record with the fields common to all stages.

    *extra_fields* lets each stage add its own keys (e.g. ``edit_type``,
    ``target``, ``allowed_replacement_concepts``).
    """
    record: Dict[str, Any] = {
        "concept_id": source_record.get("concept_id"),
        "raw_concept": source_record.get("raw_concept"),
        "status": status,
        "generation_mode": generation_mode,
        "attempt_count": attempt_count,
        "raw_model_response": raw_model_response,
        "parsed_record": dict(parsed_record) if parsed_record is not None else None,
        "errors": list(errors),
        "runtime": dict(runtime),
    }
    source_image_id = source_record.get("source_image_id")
    if isinstance(source_image_id, str) and source_image_id.strip():
        record["source_image_id"] = source_image_id
    if extra_fields:
        record.update(extra_fields)
    return record


# ---------------------------------------------------------------------------
# Resume helpers
# ---------------------------------------------------------------------------


def read_successful_concept_ids(
    canonical_path: Path,
    *,
    read_jsonl_fn: Callable[..., List[Dict[str, Any]]] = read_jsonl,
) -> set[str]:
    """Return source keys already present in the canonical success JSONL.

    The historical function name is kept for stage compatibility.  Returned
    keys are ``source_image_id`` when present, otherwise legacy ``concept_id``.
    """
    return {
        key
        for record in read_jsonl_fn(canonical_path)
        for key in [source_record_key(record)]
        if key is not None
    }


def prepare_run_records(
    source_records: List[Dict[str, Any]],
    canonical_path: Path,
    *,
    force: bool,
    limit: int | None,
    read_successful_fn: Callable[..., set[str]] | None = None,
    error_class: type = PipelineError,
) -> tuple[List[Dict[str, Any]], int]:
    """Filter records for a resumable run, skipping already-successful ones."""
    if limit is not None and limit < 0:
        raise error_class("limit must be non-negative")

    if read_successful_fn is None:
        read_successful_fn = read_successful_concept_ids
    successful_ids = set() if force else read_successful_fn(canonical_path)

    pending: List[Dict[str, Any]] = []
    skipped = 0
    for record in source_records:
        source_key = source_record_key(record)
        if source_key is not None and source_key in successful_ids:
            skipped += 1
            continue
        pending.append(record)

    if limit is not None:
        pending = pending[:limit]

    return pending, skipped


# ---------------------------------------------------------------------------
# Generic batch processing loop
# ---------------------------------------------------------------------------


def run_batch(
    records: List[Dict[str, Any]],
    *,
    infer_one: Callable[..., str],
    output_dir: Path,
    runtime: RuntimeConfig,
    retries: int,
    canonical_filename: str,
    raw_filename: str,
    parse_fn: Callable[[str], Mapping[str, Any]],
    validate_fn: Callable[[Mapping[str, Any], Dict[str, Any]], Mapping[str, Any]],
    audit_fn: Callable[..., Dict[str, Any]],
    error_class: type = PipelineError,
    pre_check: Callable[[Dict[str, Any], Path], tuple[Mapping[str, Any], str] | None]
    | None = None,
    overwrite_output: bool = False,
) -> BatchSummary:
    """Generic batch-processing loop shared by all pipeline stages.

    Parameters
    ----------
    records : list
        Work items to process.
    infer_one : callable
        Stage-specific inference closure.  Its signature varies across stages;
        ``run_batch`` never inspects the arguments — it passes ``record`` and
        expects a ``str`` response.
    parse_fn : callable
        ``parse_fn(raw_response) -> parsed_dict``.
    validate_fn : callable
        ``validate_fn(parsed_dict, record) -> canonical_record``.
    audit_fn : callable
        ``audit_fn(record, *, status, generation_mode, attempt_count,
        raw_model_response, parsed_record, errors, runtime) -> audit_dict``.
    pre_check : callable, optional
        ``pre_check(record, canonical_path) -> (canonical_record, mode) | None``.
        When it returns a tuple the record is written as a deterministic success
        without calling the model.
    """
    validate_retries(retries, error_class=error_class)

    summary = BatchSummary(total=len(records))
    canonical_path = output_dir / canonical_filename
    raw_path = output_dir / raw_filename

    if overwrite_output:
        for path in (canonical_path, raw_path):
            if path.exists():
                path.unlink()

    for record in records:
        summary.processed += 1
        started_at = time.monotonic()

        # --- optional deterministic pre-check (reject / image missing) ---
        if pre_check is not None:
            pre_result = pre_check(record, canonical_path)
            if pre_result is not None:
                parsed_record, generation_mode = pre_result
                elapsed_seconds = time.monotonic() - started_at
                append_jsonl(canonical_path, parsed_record)
                append_jsonl(
                    raw_path,
                    audit_fn(
                        record,
                        status="success",
                        generation_mode=generation_mode,
                        attempt_count=0,
                        raw_model_response=None,
                        parsed_record=parsed_record,
                        errors=[],
                        runtime=runtime_payload(runtime, elapsed_seconds),
                    ),
                )
                summary.succeeded += 1
                continue

        # --- inference with retries ---
        errors: List[str] = []
        raw_model_response: Any = None
        parsed_record: Dict[str, Any] | None = None
        attempt_count = 0

        for _ in range(retries + 1):
            attempt_count += 1
            try:
                raw_model_response = infer_one(record)
                parsed = parse_fn(raw_model_response)
                parsed_record = validate_fn(parsed, record)
            except error_class as error:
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
                audit_fn(
                    record,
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
            audit_fn(
                record,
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


# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------

SOURCE_CONTEXT_KEYS = (
    "concept_id",
    "raw_concept",
    "main_object_description",
    "semantic_description",
    "attribute_description",
    "spatial_description",
    "background_description",
)

DEFAULT_MODEL_PATH = "OpenGVLab/InternVL3_5-38B"
DEFAULT_GPUS = "0,1,2,3"
DEFAULT_MAX_NEW_TOKENS = 1024
DEFAULT_RETRIES = 2
