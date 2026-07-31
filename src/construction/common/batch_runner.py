"""Shared batched inference utility for text-only prompt generation runners.

Provides :func:`run_batched_inference` which groups jobs into batches,
calls ``client.chat_text_batch()``, and processes each response
individually with per-item retry and per-item JSONL flushing.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence


# ---------------------------------------------------------------------------
# Lightweight result type (mirrors each core module's BatchSummary)
# ---------------------------------------------------------------------------


@dataclass
class BatchResult:
    """Summary returned by :func:`run_batched_inference`."""

    total: int = 0
    processed: int = 0
    succeeded: int = 0
    failed: int = 0
    skipped: int = 0


# ---------------------------------------------------------------------------
# Helper: append a single JSONL record
# ---------------------------------------------------------------------------


def _append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(dict(payload), ensure_ascii=False, separators=(",", ":"))
        )
        handle.write("\n")
        handle.flush()


# ---------------------------------------------------------------------------
# Core batched inference loop
# ---------------------------------------------------------------------------


def run_batched_inference(
    *,
    jobs: Sequence[Dict[str, Any]],
    # Module-specific callables ------------------------------------------------
    build_prompt_fn: Callable[..., str],
    parse_fn: Callable[[str], Dict[str, Any]],
    validate_fn: Callable[[Mapping[str, Any], Mapping[str, Any]], Dict[str, Any]],
    infer_one_fn: Callable[[Dict[str, Any], List[str], Optional[str]], str],
    build_raw_audit_record_fn: Callable[..., Dict[str, Any]],
    runtime_payload_fn: Callable[[Any, float], Dict[str, Any]],
    # Client & config ----------------------------------------------------------
    client: Any,
    output_dir: Path,
    canonical_filename: str,
    raw_filename: str,
    runtime: Any,
    retries: int,
    batch_size: int,
    overwrite_output: bool = False,
    deterministic_record_fn: Optional[
        Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]
    ] = None,
    deterministic_generation_mode: str = "deterministic_reject",
) -> BatchResult:
    """Run text-only inference over *jobs* in batches of *batch_size*.

    The function mirrors the per-item retry / JSONL-flush semantics of each
    core module's ``run_*_batch()`` while batching the initial model call.

    Parameters
    ----------
    jobs:
        Pending job dicts (already filtered for resume).
    build_prompt_fn:
        ``fn(prompt_job, *, validation_errors=None, previous_response=None) -> str``
        Builds the prompt string for a first-attempt or retry.
    parse_fn:
        ``fn(raw_text) -> parsed_dict``  Raises on invalid JSON.
    validate_fn:
        ``fn(parsed_dict, prompt_job) -> validated_dict``  Raises on schema errors.
    infer_one_fn:
        ``fn(prompt_job, errors_list, previous_response) -> str``
        Single-item inference callback (used for individual retries).
    build_raw_audit_record_fn:
        Matches each core module's ``build_raw_audit_record()`` signature.
    runtime_payload_fn:
        Matches each core module's ``_runtime_payload()`` signature.
    deterministic_record_fn:
        Optional ``fn(job) -> parsed_record | None`` hook for jobs that should
        be flushed without model inference, such as editability rejects.
        Deterministic jobs are processed in input order and never sent through
        ``chat_text_batch()``.
    client:
        An ``InternVLLocalChat`` instance (already loaded).
    output_dir:
        Directory for canonical and raw JSONL files.
    canonical_filename / raw_filename:
        JSONL filenames (from each core module's constants).
    runtime:
        ``RuntimeConfig`` dataclass from the calling core module.
    retries:
        Max per-item retry attempts after the batch response.
    batch_size:
        Number of prompts per batch call (must be >= 1).
    overwrite_output:
        If *True*, delete existing JSONL files before starting.
    """

    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    pending = list(jobs)
    result = BatchResult(total=len(pending))
    canonical_path = output_dir / canonical_filename
    raw_path = output_dir / raw_filename

    if overwrite_output:
        for path in (canonical_path, raw_path):
            if path.exists():
                path.unlink()

    def process_one_with_model_response(
        job: Dict[str, Any],
        raw_model_response: Any,
        *,
        attempt_count: int,
        started_at: float,
    ) -> None:
        nonlocal result
        errors: List[str] = []
        parsed_record: Optional[Dict[str, Any]] = None

        try:
            parsed = parse_fn(raw_model_response)
            parsed_record = validate_fn(parsed, job)
        except Exception as error:
            errors.append(str(error))

        if parsed_record is None:
            for _ in range(retries):
                attempt_count += 1
                try:
                    previous_response = (
                        raw_model_response
                        if isinstance(raw_model_response, str)
                        else None
                    )
                    raw_model_response = infer_one_fn(
                        job, list(errors), previous_response
                    )
                    parsed = parse_fn(raw_model_response)
                    parsed_record = validate_fn(parsed, job)
                except Exception as error:
                    errors.append(str(error))
                else:
                    break

        elapsed_seconds = time.monotonic() - started_at
        runtime_data = runtime_payload_fn(runtime, elapsed_seconds)

        if parsed_record is not None:
            _append_jsonl(canonical_path, parsed_record)
            _append_jsonl(
                raw_path,
                build_raw_audit_record_fn(
                    job,
                    status="success",
                    generation_mode="model",
                    attempt_count=attempt_count,
                    raw_model_response=raw_model_response,
                    parsed_record=parsed_record,
                    errors=[],
                    runtime=runtime_data,
                ),
            )
            result.succeeded += 1
            return

        _append_jsonl(
            raw_path,
            build_raw_audit_record_fn(
                job,
                status="failure",
                generation_mode="model",
                attempt_count=attempt_count,
                raw_model_response=raw_model_response,
                parsed_record=None,
                errors=errors,
                runtime=runtime_data,
            ),
        )
        result.failed += 1

    def process_one_individually(job: Dict[str, Any]) -> None:
        started_at = time.monotonic()
        result.processed += 1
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
                raw_model_response = infer_one_fn(job, list(errors), previous_response)
                parsed = parse_fn(raw_model_response)
                parsed_record = validate_fn(parsed, job)
            except Exception as error:
                errors.append(str(error))
            else:
                break

        elapsed_seconds = time.monotonic() - started_at
        runtime_data = runtime_payload_fn(runtime, elapsed_seconds)

        if parsed_record is not None:
            _append_jsonl(canonical_path, parsed_record)
            _append_jsonl(
                raw_path,
                build_raw_audit_record_fn(
                    job,
                    status="success",
                    generation_mode="model",
                    attempt_count=attempt_count,
                    raw_model_response=raw_model_response,
                    parsed_record=parsed_record,
                    errors=[],
                    runtime=runtime_data,
                ),
            )
            result.succeeded += 1
            return

        _append_jsonl(
            raw_path,
            build_raw_audit_record_fn(
                job,
                status="failure",
                generation_mode="model",
                attempt_count=attempt_count,
                raw_model_response=raw_model_response,
                parsed_record=None,
                errors=errors,
                runtime=runtime_data,
            ),
        )
        result.failed += 1

    while pending:
        deterministic_record = (
            deterministic_record_fn(pending[0])
            if deterministic_record_fn is not None
            else None
        )
        if deterministic_record is not None:
            job = pending.pop(0)
            started_at = time.monotonic()
            result.processed += 1
            runtime_data = runtime_payload_fn(runtime, time.monotonic() - started_at)
            _append_jsonl(canonical_path, deterministic_record)
            _append_jsonl(
                raw_path,
                build_raw_audit_record_fn(
                    job,
                    status="success",
                    generation_mode=deterministic_generation_mode,
                    attempt_count=0,
                    raw_model_response=None,
                    parsed_record=deterministic_record,
                    errors=[],
                    runtime=runtime_data,
                ),
            )
            result.succeeded += 1
            continue

        # 1. Take up to batch_size consecutive model-backed items. Stop before
        # deterministic jobs so output flushing stays in input order.
        batch_jobs: List[Dict[str, Any]] = []
        while pending and len(batch_jobs) < batch_size:
            if (
                deterministic_record_fn is not None
                and deterministic_record_fn(pending[0]) is not None
            ):
                break
            batch_jobs.append(pending.pop(0))

        # 2. Build prompts (first attempt, no error feedback)
        prompts: List[str] = []
        for job in batch_jobs:
            prompt = build_prompt_fn(
                job,
                validation_errors=None,
                previous_response=None,
            )
            prompts.append(prompt)

        # 3. Batch inference
        batch_responses: Optional[List[str]] = None
        try:
            batch_responses = client.chat_text_batch(prompts)
        except Exception:
            # Batch-level failure (e.g. OOM): preserve already completed
            # records by falling back to per-item inference for this batch.
            for job in batch_jobs:
                process_one_individually(job)
            continue

        # 4. Process each item individually
        for idx, job in enumerate(batch_jobs):
            result.processed += 1
            started_at = time.monotonic()
            process_one_with_model_response(
                job,
                batch_responses[idx],
                attempt_count=1,
                started_at=started_at,
            )

    return result
