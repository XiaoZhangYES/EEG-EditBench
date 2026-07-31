from __future__ import annotations

from .prompt_loader import render_prompt

import time
from collections import deque
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Mapping as TypingMapping

from .common.pipeline_common import (
    BatchSummary,
    PipelineError,
    PipelineParseError,
    PipelineValidationError,
    RuntimeConfig,
    append_jsonl,
    build_raw_audit_record_base,
    parse_model_json,
    require_non_empty_string,
    runtime_payload,
    validate_retries,
)
from .common import pipeline_common


CANONICAL_FILENAME = "source_understanding.jsonl"
RAW_FILENAME = "source_understanding_raw.jsonl"

SOURCE_SCHEMA_KEYS = (
    "concept_id",
    "raw_concept",
    "main_object_description",
    "semantic_description",
    "attribute_description",
    "spatial_description",
    "background_description",
    "editability",
)

EDITABILITY_VALUES = ("accept", "borderline", "reject")
EDITABILITY_KEYS = (
    "semantic_replacement",
    "attribute_edit",
    "background_edit",
    "removal_edit",
)
EDITABILITY_ENTRY_KEYS = ("status", "reason")


# ---------------------------------------------------------------------------
# Exception classes (inherit from pipeline base classes)
# ---------------------------------------------------------------------------


class SourceUnderstandingError(PipelineError):
    """Base exception for source understanding core failures."""


class SourceUnderstandingParseError(SourceUnderstandingError, PipelineParseError):
    """Raised when a model response cannot be parsed as one JSON object."""


class SourceUnderstandingValidationError(
    SourceUnderstandingError, PipelineValidationError
):
    """Raised when a parsed source understanding record violates the schema."""


# ---------------------------------------------------------------------------
# Wrapped common functions (raise SourceUnderstandingError, not PipelineError)
# ---------------------------------------------------------------------------


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Read a UTF-8 JSONL file as a list of JSON objects."""
    return pipeline_common.read_jsonl(path, error_class=SourceUnderstandingError)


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
    limit: int | None,
) -> tuple[List[Dict[str, Any]], int]:
    """Filter manifest records for a resumable source-understanding run."""
    if limit is not None and limit < 0:
        raise SourceUnderstandingError("limit must be non-negative")

    successful_source_image_ids: set[str] = set()
    successful_legacy_concept_ids: set[str] = set()
    if not force:
        for record in read_jsonl(canonical_path):
            source_image_id = record.get("source_image_id")
            if isinstance(source_image_id, str) and source_image_id.strip():
                successful_source_image_ids.add(source_image_id)
                continue
            concept_id = record.get("concept_id")
            if isinstance(concept_id, str) and concept_id.strip():
                successful_legacy_concept_ids.add(concept_id)

    pending: List[Dict[str, Any]] = []
    skipped = 0
    for record in source_records:
        source_image_id = record.get("source_image_id")
        if isinstance(source_image_id, str) and source_image_id.strip():
            if source_image_id in successful_source_image_ids:
                skipped += 1
                continue
        elif record.get("concept_id") in successful_legacy_concept_ids:
            skipped += 1
            continue
        pending.append(record)

    if limit is not None:
        pending = pending[:limit]

    return pending, skipped


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------


def build_source_understanding_prompt(concept_id: str, raw_concept: str) -> str:
    """Build the source-understanding prompt for one manifest concept."""
    return render_prompt(
        "source_understanding.md",
        concept_id=concept_id,
        raw_concept=raw_concept,
    )


# ---------------------------------------------------------------------------
# Stage-specific validation helpers
# ---------------------------------------------------------------------------


def _require_non_empty_string(record: Mapping[str, Any], key: str) -> str:
    return require_non_empty_string(
        record, key, error_class=SourceUnderstandingValidationError
    )


def _validate_editability_entry(
    editability: Mapping[str, Any],
    key: str,
) -> dict[str, Any]:
    value = editability.get(key)
    if not isinstance(value, Mapping):
        raise SourceUnderstandingValidationError(f"{key} must be a JSON object")
    if set(value.keys()) != set(EDITABILITY_ENTRY_KEYS):
        raise SourceUnderstandingValidationError(
            f"{key} keys must exactly match {list(EDITABILITY_ENTRY_KEYS)}"
        )

    status = value.get("status")
    if status not in EDITABILITY_VALUES:
        raise SourceUnderstandingValidationError(
            f"{key}.status must be one of {list(EDITABILITY_VALUES)}"
        )

    reason = value.get("reason")
    if status == "accept":
        if reason is not None:
            raise SourceUnderstandingValidationError(
                f"{key}.reason must be null when {key}.status is accept"
            )
    else:
        if not isinstance(reason, str) or not reason.strip():
            raise SourceUnderstandingValidationError(
                f"{key}.reason must be a non-empty string when {key}.status is borderline or reject"
            )

    return {"status": status, "reason": reason}


def validate_source_record(
    record: Mapping[str, Any],
    manifest_record: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate and normalize one source understanding record."""
    if not isinstance(record, Mapping):
        raise SourceUnderstandingValidationError("record must be a JSON object")

    expected_keys = set(SOURCE_SCHEMA_KEYS)
    if set(record.keys()) != expected_keys:
        raise SourceUnderstandingValidationError(
            f"schema keys must exactly match {list(SOURCE_SCHEMA_KEYS)}"
        )

    concept_id = _require_non_empty_string(record, "concept_id")
    raw_concept = _require_non_empty_string(record, "raw_concept")
    if concept_id != manifest_record.get("concept_id"):
        raise SourceUnderstandingValidationError(
            "concept_id does not match manifest record"
        )
    if raw_concept != manifest_record.get("raw_concept"):
        raise SourceUnderstandingValidationError(
            "raw_concept does not match manifest record"
        )

    main_object_description = _require_non_empty_string(
        record, "main_object_description"
    )
    semantic_description = _require_non_empty_string(record, "semantic_description")
    attribute_description = _require_non_empty_string(record, "attribute_description")
    spatial_description = _require_non_empty_string(record, "spatial_description")
    background_description = _require_non_empty_string(record, "background_description")

    editability = record.get("editability")
    if not isinstance(editability, Mapping):
        raise SourceUnderstandingValidationError("editability must be a JSON object")
    if set(editability.keys()) != set(EDITABILITY_KEYS):
        raise SourceUnderstandingValidationError(
            f"editability keys must exactly match {list(EDITABILITY_KEYS)}"
        )

    validated_editability = {
        key: _validate_editability_entry(editability, key) for key in EDITABILITY_KEYS
    }

    validated_record = {
        "concept_id": concept_id,
        "raw_concept": raw_concept,
        "main_object_description": main_object_description,
        "semantic_description": semantic_description,
        "attribute_description": attribute_description,
        "spatial_description": spatial_description,
        "background_description": background_description,
        "editability": validated_editability,
    }
    source_image_id = manifest_record.get("source_image_id")
    if isinstance(source_image_id, str) and source_image_id.strip():
        validated_record["source_image_id"] = source_image_id
        validated_record["image_path"] = manifest_record.get("image_path")
    return validated_record


# ---------------------------------------------------------------------------
# Manifest helpers
# ---------------------------------------------------------------------------


def read_manifest(path: Path) -> List[Dict[str, Any]]:
    """Read and validate source-understanding runner manifest records."""
    if not path.exists():
        raise SourceUnderstandingError(f"manifest path does not exist: {path}")

    records = read_jsonl(path)
    required_keys = ("concept_id", "raw_concept", "image_path")
    for index, record in enumerate(records, start=1):
        for key in required_keys:
            value = record.get(key)
            if not isinstance(value, str) or not value.strip():
                raise SourceUnderstandingError(
                    f"{path}: manifest record {index} {key} must be a non-empty string"
                )
        source_image_id = record.get("source_image_id")
        if source_image_id is not None and (
            not isinstance(source_image_id, str) or not source_image_id.strip()
        ):
            raise SourceUnderstandingError(
                f"{path}: manifest record {index} source_image_id must be a non-empty string when present"
            )
    return records


def find_manifest_record_for_prompt(
    manifest_records: List[Dict[str, Any]],
    key: str,
) -> Dict[str, Any]:
    """Find one manifest record for prompt debugging.

    Image-level train records should be addressed by ``source_image_id``.
    Legacy concept-level records can still be addressed by unique
    ``concept_id``.
    """
    for record in manifest_records:
        if record.get("source_image_id") == key:
            return record

    concept_matches = [
        record for record in manifest_records if record.get("concept_id") == key
    ]
    if not concept_matches:
        raise SourceUnderstandingError(f"manifest record not found for key: {key}")
    if len(concept_matches) > 1:
        source_image_ids = [
            record.get("source_image_id")
            for record in concept_matches
            if isinstance(record.get("source_image_id"), str)
            and record.get("source_image_id")
        ]
        detail = (
            f"; use source_image_id such as {source_image_ids[0]}"
            if source_image_ids
            else ""
        )
        raise SourceUnderstandingError(
            f"ambiguous concept_id for print-prompt: {key}{detail}"
        )
    return concept_matches[0]


# ---------------------------------------------------------------------------
# Audit record builder (stage-specific wrapper)
# ---------------------------------------------------------------------------


def _build_raw_audit_record(
    manifest_record: Mapping[str, Any],
    *,
    status: str,
    attempt_count: int,
    raw_model_response: Any,
    parsed_record: Mapping[str, Any] | None,
    errors: List[str],
    runtime: Mapping[str, Any],
) -> Dict[str, Any]:
    extra_fields = {"image_path": manifest_record.get("image_path")}
    source_image_id = manifest_record.get("source_image_id")
    if isinstance(source_image_id, str) and source_image_id.strip():
        extra_fields["source_image_id"] = source_image_id
    return build_raw_audit_record_base(
        manifest_record,
        status=status,
        generation_mode="model",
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

InferOne = Callable[[TypingMapping[str, Any]], str]
PreprocessOne = Callable[[TypingMapping[str, Any]], Any]
InferPreprocessed = Callable[[TypingMapping[str, Any], Any], str]


@dataclass
class _QueuedPreprocess:
    manifest_record: Dict[str, Any]
    started_at: float
    future: Future[Any] | None
    precheck_errors: List[str]


def _image_precheck_errors(manifest_record: TypingMapping[str, Any]) -> List[str]:
    image_path_value = manifest_record.get("image_path")
    image_path = Path(image_path_value) if isinstance(image_path_value, str) else None
    if image_path is None or not image_path.is_file():
        return [f"image_path is not readable: {image_path_value}"]
    return []


def _write_source_failure(
    raw_path: Path,
    manifest_record: TypingMapping[str, Any],
    *,
    started_at: float,
    attempt_count: int,
    raw_model_response: Any,
    errors: List[str],
    runtime: RuntimeConfig,
) -> None:
    elapsed_seconds = time.monotonic() - started_at
    append_jsonl(
        raw_path,
        _build_raw_audit_record(
            manifest_record,
            status="failure",
            attempt_count=attempt_count,
            raw_model_response=raw_model_response,
            parsed_record=None,
            errors=errors,
            runtime=runtime_payload(runtime, elapsed_seconds),
        ),
    )


def _write_source_success(
    canonical_path: Path,
    raw_path: Path,
    manifest_record: TypingMapping[str, Any],
    *,
    started_at: float,
    attempt_count: int,
    raw_model_response: Any,
    parsed_record: Mapping[str, Any],
    runtime: RuntimeConfig,
) -> None:
    elapsed_seconds = time.monotonic() - started_at
    append_jsonl(canonical_path, parsed_record)
    append_jsonl(
        raw_path,
        _build_raw_audit_record(
            manifest_record,
            status="success",
            attempt_count=attempt_count,
            raw_model_response=raw_model_response,
            parsed_record=parsed_record,
            errors=[],
            runtime=runtime_payload(runtime, elapsed_seconds),
        ),
    )


def _run_inference_with_retries(
    manifest_record: TypingMapping[str, Any],
    *,
    infer: Callable[[], str],
    retries: int,
) -> tuple[Dict[str, Any] | None, Any, List[str], int]:
    errors: List[str] = []
    raw_model_response: Any = None
    parsed_record: Dict[str, Any] | None = None
    attempt_count = 0

    for _ in range(retries + 1):
        attempt_count += 1
        try:
            raw_model_response = infer()
            parsed = parse_model_json(
                raw_model_response, parse_error_class=SourceUnderstandingParseError
            )
            parsed_record = validate_source_record(parsed, manifest_record)
        except SourceUnderstandingError as error:
            errors.append(str(error))
        except Exception as error:
            errors.append(str(error))
        else:
            break

    return parsed_record, raw_model_response, errors, attempt_count


def _run_source_understanding_preprocessed_batch(
    records: List[Dict[str, Any]],
    *,
    preprocess_one: PreprocessOne,
    infer_preprocessed: InferPreprocessed,
    output_dir: Path,
    runtime: RuntimeConfig,
    retries: int,
    overwrite_output: bool,
    preprocess_workers: int,
    preprocess_queue_depth: int,
) -> BatchSummary:
    if preprocess_workers < 1:
        raise SourceUnderstandingError("preprocess_workers must be >= 1")
    if preprocess_queue_depth < 1:
        raise SourceUnderstandingError("preprocess_queue_depth must be >= 1")

    summary = BatchSummary(total=len(records))
    canonical_path = output_dir / CANONICAL_FILENAME
    raw_path = output_dir / RAW_FILENAME
    if overwrite_output:
        for path in (canonical_path, raw_path):
            if path.exists():
                path.unlink()

    record_iter = iter(records)
    queue: Deque[_QueuedPreprocess] = deque()

    def submit_until_full(executor: ThreadPoolExecutor) -> None:
        while len(queue) < preprocess_queue_depth:
            try:
                manifest_record = next(record_iter)
            except StopIteration:
                return
            summary.processed += 1
            started_at = time.monotonic()
            precheck_errors = _image_precheck_errors(manifest_record)
            if precheck_errors:
                queue.append(
                    _QueuedPreprocess(
                        manifest_record=manifest_record,
                        started_at=started_at,
                        future=None,
                        precheck_errors=precheck_errors,
                    )
                )
                continue
            queue.append(
                _QueuedPreprocess(
                    manifest_record=manifest_record,
                    started_at=started_at,
                    future=executor.submit(preprocess_one, manifest_record),
                    precheck_errors=[],
                )
            )

    with ThreadPoolExecutor(max_workers=preprocess_workers) as executor:
        submit_until_full(executor)
        while queue:
            queued = queue.popleft()
            manifest_record = queued.manifest_record

            if queued.precheck_errors:
                _write_source_failure(
                    raw_path,
                    manifest_record,
                    started_at=queued.started_at,
                    attempt_count=0,
                    raw_model_response=None,
                    errors=queued.precheck_errors,
                    runtime=runtime,
                )
                summary.failed += 1
                submit_until_full(executor)
                continue

            try:
                prepared_image = (
                    queued.future.result() if queued.future is not None else None
                )
            except Exception as error:
                _write_source_failure(
                    raw_path,
                    manifest_record,
                    started_at=queued.started_at,
                    attempt_count=0,
                    raw_model_response=None,
                    errors=[str(error)],
                    runtime=runtime,
                )
                summary.failed += 1
                submit_until_full(executor)
                continue

            parsed_record, raw_model_response, errors, attempt_count = (
                _run_inference_with_retries(
                    manifest_record,
                    infer=lambda record=manifest_record, prepared=prepared_image: (
                        infer_preprocessed(
                            record,
                            prepared,
                        )
                    ),
                    retries=retries,
                )
            )

            if parsed_record is not None:
                _write_source_success(
                    canonical_path,
                    raw_path,
                    manifest_record,
                    started_at=queued.started_at,
                    attempt_count=attempt_count,
                    raw_model_response=raw_model_response,
                    parsed_record=parsed_record,
                    runtime=runtime,
                )
                summary.succeeded += 1
            else:
                _write_source_failure(
                    raw_path,
                    manifest_record,
                    started_at=queued.started_at,
                    attempt_count=attempt_count,
                    raw_model_response=raw_model_response,
                    errors=errors,
                    runtime=runtime,
                )
                summary.failed += 1
            submit_until_full(executor)

    return summary


def run_source_understanding_batch(
    manifest_records: List[Dict[str, Any]],
    *,
    infer_one: InferOne,
    output_dir: Path,
    runtime: RuntimeConfig,
    retries: int,
    overwrite_output: bool = False,
    preprocess_one: PreprocessOne | None = None,
    infer_preprocessed: InferPreprocessed | None = None,
    preprocess_workers: int = 0,
    preprocess_queue_depth: int | None = None,
) -> BatchSummary:
    """Run source-understanding inference with retries and raw audit JSONL output."""
    validate_retries(retries, error_class=SourceUnderstandingError)

    records = list(manifest_records)
    if preprocess_workers < 0:
        raise SourceUnderstandingError("preprocess_workers must be non-negative")
    if preprocess_workers > 0:
        if preprocess_one is None or infer_preprocessed is None:
            raise SourceUnderstandingError(
                "preprocess_one and infer_preprocessed are required when preprocess_workers > 0"
            )
        queue_depth = (
            preprocess_queue_depth
            if preprocess_queue_depth is not None
            else preprocess_workers
        )
        return _run_source_understanding_preprocessed_batch(
            records,
            preprocess_one=preprocess_one,
            infer_preprocessed=infer_preprocessed,
            output_dir=output_dir,
            runtime=runtime,
            retries=retries,
            overwrite_output=overwrite_output,
            preprocess_workers=preprocess_workers,
            preprocess_queue_depth=queue_depth,
        )

    summary = BatchSummary(total=len(records))
    canonical_path = output_dir / CANONICAL_FILENAME
    raw_path = output_dir / RAW_FILENAME
    if overwrite_output:
        for path in (canonical_path, raw_path):
            if path.exists():
                path.unlink()

    for manifest_record in records:
        summary.processed += 1
        started_at = time.monotonic()
        errors: List[str] = []
        raw_model_response: Any = None
        parsed_record: Dict[str, Any] | None = None

        # Image pre-check: skip inference if image is missing
        errors = _image_precheck_errors(manifest_record)
        if errors:
            _write_source_failure(
                raw_path,
                manifest_record,
                started_at=started_at,
                attempt_count=0,
                raw_model_response=None,
                errors=errors,
                runtime=runtime,
            )
            summary.failed += 1
            continue

        # Inference with retries
        parsed_record, raw_model_response, errors, attempt_count = (
            _run_inference_with_retries(
                manifest_record,
                infer=lambda record=manifest_record: infer_one(record),
                retries=retries,
            )
        )

        if parsed_record is not None:
            _write_source_success(
                canonical_path,
                raw_path,
                manifest_record,
                started_at=started_at,
                attempt_count=attempt_count,
                raw_model_response=raw_model_response,
                parsed_record=parsed_record,
                runtime=runtime,
            )
            summary.succeeded += 1
            continue

        _write_source_failure(
            raw_path,
            manifest_record,
            started_at=started_at,
            attempt_count=attempt_count,
            raw_model_response=raw_model_response,
            errors=errors,
            runtime=runtime,
        )
        summary.failed += 1

    return summary
