"""Shared CLI helpers for all pipeline runner scripts.

This module extracts the boilerplate duplicated across the 9 ``run_*.py``
scripts: argparse arguments, model initialization, output formatting, and
record lookup helpers.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

from .pipeline_common import RuntimeConfig


def ensure_tools_path() -> None:
    """Compatibility no-op; the public adapter is an installed module."""


# ---------------------------------------------------------------------------
# Argparse helpers
# ---------------------------------------------------------------------------


def add_common_args(
    parser: argparse.ArgumentParser,
    *,
    default_model_path: str,
    default_gpus: str,
    default_max_new_tokens: int,
    default_retries: int,
) -> None:
    """Add the arguments shared by ALL runner scripts.

    ``--source-understanding`` and ``--output-dir`` are NOT included because
    each runner provides its own default values for these arguments.  Callers
    should add them before calling this function.
    """
    parser.add_argument("--model-path", default=default_model_path)
    parser.add_argument("--gpus", default=default_gpus)
    parser.add_argument("--max-new-tokens", type=int, default=default_max_new_tokens)
    parser.add_argument("--retries", type=int, default=default_retries)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--print-prompt",
        default=None,
        help="Print the dynamic prompt for one concept_id and exit.",
    )


def add_generation_args(
    parser: argparse.ArgumentParser,
    *,
    default_max_new_tokens: int = 1024,
    default_gpus: str = "0,1,2,3",
    default_retries: int = 2,
) -> None:
    """Add arguments for a generation-stage runner (convenience wrapper)."""
    add_common_args(
        parser,
        default_model_path=str(
            Path(__file__).resolve().parent / "pipeline_common.py"  # placeholder
        ),
        default_gpus=default_gpus,
        default_max_new_tokens=default_max_new_tokens,
        default_retries=default_retries,
    )


def add_prompt_args(
    parser: argparse.ArgumentParser,
    *,
    default_max_new_tokens: int = 768,
    default_gpus: str = "0,1,2,3,4,5,6,7",
    default_retries: int = 2,
) -> None:
    """Add arguments for a prompt-stage runner (convenience wrapper)."""
    add_common_args(
        parser,
        default_model_path=str(
            Path(__file__).resolve().parent / "pipeline_common.py"  # placeholder
        ),
        default_gpus=default_gpus,
        default_max_new_tokens=default_max_new_tokens,
        default_retries=default_retries,
    )
    parser.add_argument("--batch-size", type=int, default=1)


# ---------------------------------------------------------------------------
# Model initialization helpers
# ---------------------------------------------------------------------------


def init_client(
    *,
    model_path: str,
    gpus: str,
    max_new_tokens: int,
    max_tiles: int | None = None,
):
    """Create and return the bundled local InternVL adapter."""
    from adapters.internvl import InternVLLocalChat

    kwargs: Dict[str, Any] = {
        "model_path": model_path,
        "gpus": gpus,
        "max_new_tokens": max_new_tokens,
    }
    if max_tiles is not None:
        kwargs["max_tiles"] = max_tiles
    return InternVLLocalChat(**kwargs)


def smart_load_client(
    client,
    *,
    has_non_reject_records: bool = True,
) -> None:
    """Preflight and optionally load the model.

    Generation runners that support deterministic reject pass
    ``has_non_reject_records=False`` when all pending records are rejects,
    avoiding a costly model load.
    """
    estimate = client.preflight()
    print(f"  GPU estimate: {estimate}")
    if has_non_reject_records:
        print("Loading model (this may take a while)...")
        client.load()
        print("  Model loaded.")
    return estimate


def build_runtime(
    client,
    *,
    max_new_tokens: int,
    max_tiles: int | None = None,
) -> RuntimeConfig:
    """Build a :class:`RuntimeConfig` from a loaded client."""
    base = client.runtime_base()
    return RuntimeConfig(
        backend=base["backend"],
        model=base["model"],
        gpus=list(base["gpus"]),
        max_new_tokens=max_new_tokens,
        max_tiles=max_tiles,
    )


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------


def print_args(args: argparse.Namespace) -> None:
    """Print all parsed CLI arguments."""
    for key, value in vars(args).items():
        print(f"{key}: {value}")
    print("-" * 40)


def print_summary(summary) -> None:
    """Print the standard 5-field batch summary."""
    print("-" * 40)
    print("Summary:")
    print(f"  total:     {summary.total}")
    print(f"  processed: {summary.processed}")
    print(f"  succeeded: {summary.succeeded}")
    print(f"  failed:    {summary.failed}")
    print(f"  skipped:   {summary.skipped}")


# ---------------------------------------------------------------------------
# Record lookup helpers
# ---------------------------------------------------------------------------


def find_record_by_key(
    records: List[Dict[str, Any]],
    concept_id: str,
    *,
    error_class: type = Exception,
) -> Dict[str, Any]:
    """Find a record by source key.

    ``source_image_id`` is preferred for image-level records.  Legacy
    ``concept_id`` lookup is supported only when it identifies one record.
    """
    for record in records:
        if record.get("source_image_id") == concept_id:
            return record

    concept_matches = [
        record for record in records if record.get("concept_id") == concept_id
    ]
    if not concept_matches:
        raise error_class(f"record key not found in records: {concept_id}")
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
        raise error_class(
            f"ambiguous concept_id for record lookup: {concept_id}{detail}"
        )
    return concept_matches[0]


def find_prompt_job(
    prompt_jobs: List[Dict[str, Any]],
    key: str,
    *,
    key_fields: tuple[str, ...],
    error_class: type = Exception,
) -> Dict[str, Any]:
    """Find a prompt job by a colon-separated composite key.

    *key_fields* names the fields that make up the key, e.g.
    ``("concept_id", "attribute_type", "target_attribute")`` for attribute
    prompt jobs.  The user passes ``--print-prompt 00008:color:red`` and this
    function matches it against the corresponding fields in each job's
    ``target`` dict.
    """
    parts = key.split(":")
    if len(parts) != len(key_fields):
        raise error_class(
            f"Expected {len(key_fields)} colon-separated parts ({':'.join(key_fields)}), "
            f"got {len(parts)}: {key}"
        )

    for job in prompt_jobs:
        match = True
        for i, field_name in enumerate(key_fields):
            if field_name == "concept_id":
                if str(job.get("concept_id", "")) != parts[i]:
                    match = False
                    break
            else:
                target = job.get("target", {})
                if str(target.get(field_name, "")) != parts[i]:
                    match = False
                    break
        if match:
            return job

    raise error_class(f"Prompt job not found for key: {key}")
