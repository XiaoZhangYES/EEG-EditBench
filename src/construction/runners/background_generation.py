#!/usr/bin/env python3
"""Background Generation Batch Runner CLI.

Usage:
    python run_background_generation.py \
        --source-understanding source_understanding/source_understanding.jsonl \
        --output-dir background_generation \
        --model-path OpenGVLab/InternVL3_5-38B \
        --gpus 0,1,2,3 \
        --max-new-tokens 1024 \
        --retries 2
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ..targets import background as core
from ..common.runner_utils import (
    add_common_args,
    build_runtime,
    find_record_by_key,
    init_client,
    print_args,
    print_summary,
    smart_load_client,
)


DEFAULT_SOURCE_UNDERSTANDING = (
    Path(__file__).resolve().parents[3]
    / "outputs"
    / "dataset_build"
    / "source_understanding"
    / "source_understanding.jsonl"
)
DEFAULT_OUTPUT_DIR = (
    Path(__file__).resolve().parents[3] / "outputs" / "dataset_build" / "targets"
)
DEFAULT_MODEL_PATH = "OpenGVLab/InternVL3_5-38B"
DEFAULT_GPUS = "0,1,2,3"
DEFAULT_MAX_NEW_TOKENS = 1024
DEFAULT_RETRIES = 2


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run background generation over source-understanding records."
    )
    parser.add_argument(
        "--source-understanding", type=Path, default=DEFAULT_SOURCE_UNDERSTANDING
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    add_common_args(
        parser,
        default_model_path=DEFAULT_MODEL_PATH,
        default_gpus=DEFAULT_GPUS,
        default_max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
        default_retries=DEFAULT_RETRIES,
    )
    parser.add_argument("--batch-size", type=int, default=1)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    print_args(args)
    if args.batch_size < 1:
        raise core.BackgroundGenerationError("batch-size must be >= 1")

    source_records = core.read_source_records(args.source_understanding)
    print(f"source records: {len(source_records)}")

    if args.print_prompt is not None:
        source_record = find_record_by_key(
            source_records,
            args.print_prompt,
            error_class=core.BackgroundGenerationError,
        )
        print(core.build_background_generation_prompt(source_record))
        return 0

    canonical_path = args.output_dir / core.CANONICAL_FILENAME
    pending, skipped = core.prepare_run_records(
        source_records,
        canonical_path,
        force=args.force,
        limit=args.limit,
    )
    print(f"skipped (already successful): {skipped}")
    print(f"pending: {len(pending)}")

    if not pending:
        print("Nothing to process.")
        return 0

    client = init_client(
        model_path=args.model_path,
        gpus=args.gpus,
        max_new_tokens=args.max_new_tokens,
    )

    non_reject_pending = [
        record
        for record in pending
        if core._background_edit_entry(record).get("status") != "reject"
    ]
    if non_reject_pending:
        smart_load_client(client)
    else:
        client.preflight()

    runtime = build_runtime(client, max_new_tokens=args.max_new_tokens)

    def infer_one(
        source_record: dict[str, object],
        validation_errors: list[str],
        previous_response: str | None,
    ) -> str:
        prompt = core.build_background_generation_prompt(
            source_record,
            validation_errors=validation_errors,
            previous_response=previous_response,
        )
        return client.chat_text(prompt)

    print(f"Running background generation on {len(pending)} records...")
    print("-" * 40)

    try:
        if args.batch_size > 1:
            from ..common.batch_runner import run_batched_inference

            def deterministic_record(source_record: dict[str, object]):
                if core._background_edit_entry(source_record).get("status") != "reject":
                    return None
                return core.validate_background_record(
                    core.build_reject_background_record(source_record),
                    source_record,
                )

            summary = run_batched_inference(
                jobs=pending,
                build_prompt_fn=core.build_background_generation_prompt,
                parse_fn=core.parse_model_json,
                validate_fn=core.validate_background_record,
                infer_one_fn=infer_one,
                build_raw_audit_record_fn=core._build_raw_audit_record,
                runtime_payload_fn=core.runtime_payload,
                client=client,
                output_dir=args.output_dir,
                canonical_filename=core.CANONICAL_FILENAME,
                raw_filename=core.RAW_FILENAME,
                runtime=runtime,
                retries=args.retries,
                batch_size=args.batch_size,
                overwrite_output=args.force,
                deterministic_record_fn=deterministic_record,
            )
        else:
            summary = core.run_background_generation_batch(
                pending,
                infer_one=infer_one,
                output_dir=args.output_dir,
                runtime=runtime,
                retries=args.retries,
                overwrite_output=args.force,
            )
    except KeyboardInterrupt:
        print("\nInterrupted. Already-flushed JSONL records are preserved.")
        return 130

    print_summary(summary)

    return 0 if summary.failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
