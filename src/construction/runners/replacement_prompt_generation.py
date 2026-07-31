#!/usr/bin/env python3
"""Semantic Replacement Edit Prompt Generation Batch Runner CLI.

Usage:
    python run_replacement_prompt_generation.py \
        --source-understanding source_understanding/source_understanding.jsonl \
        --replacement-generation replacement_generation/replacement_generation.jsonl \
        --manifest concept_manifest/concept_manifest_valid.jsonl \
        --output-dir replacement_prompt_generation \
        --model-path OpenGVLab/InternVL3_5-38B \
        --gpus 0,1,2,3 \
        --max-new-tokens 768 \
        --retries 2
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ..edit_prompts import replacement as core
from ..common.runner_utils import (
    add_prompt_args,
    build_runtime,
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
DEFAULT_REPLACEMENT_GENERATION = (
    Path(__file__).resolve().parents[3]
    / "outputs"
    / "dataset_build"
    / "targets"
    / "replacement_generation.jsonl"
)
DEFAULT_MANIFEST = (
    Path(__file__).resolve().parents[3] / "manifests" / "source_images.jsonl"
)
DEFAULT_OUTPUT_DIR = (
    Path(__file__).resolve().parents[3] / "outputs" / "dataset_build" / "edit_prompts"
)
DEFAULT_MODEL_PATH = "OpenGVLab/InternVL3_5-38B"
DEFAULT_GPUS = "0,1,2,3,4,5,6,7"
DEFAULT_MAX_NEW_TOKENS = 768
DEFAULT_RETRIES = 2


def _find_prompt_job(
    prompt_jobs: list[dict[str, object]], selector: str
) -> dict[str, object]:
    parts = selector.split(":")
    if len(parts) not in {3, 4}:
        raise core.ReplacementPromptGenerationError(
            '--print-prompt must use "concept_id:distance_level:target_concept" '
            'or "source_image_id:concept_id:distance_level:target_concept"'
        )
    source_image_id = None
    if len(parts) == 4:
        source_image_id, concept_id, distance_level, target_concept = parts
    else:
        concept_id, distance_level, target_concept = parts

    matches: list[dict[str, object]] = []
    for job in prompt_jobs:
        target = job.get("target")
        if not isinstance(target, dict):
            continue
        if (
            source_image_id is not None
            and job.get("source_image_id") != source_image_id
        ):
            continue
        if (
            job.get("concept_id") == concept_id
            and target.get("distance_level") == distance_level
            and target.get("target_concept") == target_concept
        ):
            matches.append(job)
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        source_image_ids = [
            job.get("source_image_id")
            for job in matches
            if isinstance(job.get("source_image_id"), str)
            and job.get("source_image_id")
        ]
        detail = (
            f"; use source_image_id such as {source_image_ids[0]}"
            if source_image_ids
            else ""
        )
        raise core.ReplacementPromptGenerationError(
            f"ambiguous concept_id for prompt target: {selector}{detail}"
        )
    raise core.ReplacementPromptGenerationError(f"prompt target not found: {selector}")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run semantic replacement edit-prompt generation."
    )
    parser.add_argument(
        "--source-understanding", type=Path, default=DEFAULT_SOURCE_UNDERSTANDING
    )
    parser.add_argument(
        "--replacement-generation", type=Path, default=DEFAULT_REPLACEMENT_GENERATION
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    add_prompt_args(
        parser,
        default_max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
        default_gpus=DEFAULT_GPUS,
        default_retries=DEFAULT_RETRIES,
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    print_args(args)

    source_records = core.read_source_records(args.source_understanding)
    replacement_records = core.read_replacement_records(args.replacement_generation)
    manifest_records = core.read_manifest(args.manifest)
    prompt_jobs = core.build_replacement_prompt_jobs(
        source_records=source_records,
        replacement_records=replacement_records,
        manifest_records=manifest_records,
    )

    print(f"source records: {len(source_records)}")
    print(f"replacement records: {len(replacement_records)}")
    print(f"prompt jobs: {len(prompt_jobs)}")

    if args.print_prompt is not None:
        prompt_job = _find_prompt_job(prompt_jobs, args.print_prompt)
        print(core.build_replacement_prompt_generation_prompt(prompt_job))
        return 0

    canonical_path = args.output_dir / core.CANONICAL_FILENAME
    pending, skipped = core.prepare_prompt_jobs(
        prompt_jobs,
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
    smart_load_client(client)
    runtime = build_runtime(client, max_new_tokens=args.max_new_tokens)

    def infer_one(
        prompt_job: dict[str, object],
        validation_errors: list[str],
        previous_response: str | None,
    ) -> str:
        prompt = core.build_replacement_prompt_generation_prompt(
            prompt_job,
            validation_errors=validation_errors,
            previous_response=previous_response,
        )
        return client.chat_text(prompt)

    print(f"Running replacement prompt generation on {len(pending)} targets...")
    print("-" * 40)

    try:
        if args.batch_size > 1:
            from ..common.batch_runner import run_batched_inference

            summary = run_batched_inference(
                jobs=pending,
                build_prompt_fn=core.build_replacement_prompt_generation_prompt,
                parse_fn=core.parse_model_json,
                validate_fn=core.validate_replacement_prompt_record,
                infer_one_fn=infer_one,
                build_raw_audit_record_fn=core.build_raw_audit_record,
                runtime_payload_fn=core._runtime_payload,
                client=client,
                output_dir=args.output_dir,
                canonical_filename=core.CANONICAL_FILENAME,
                raw_filename=core.RAW_FILENAME,
                runtime=runtime,
                retries=args.retries,
                batch_size=args.batch_size,
                overwrite_output=args.force,
            )
        else:
            summary = core.run_replacement_prompt_generation_batch(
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
