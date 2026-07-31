#!/usr/bin/env python3
"""Attribute Edit Prompt Generation Batch Runner CLI."""

from __future__ import annotations

import argparse
from pathlib import Path

from ..edit_prompts import attribute as core
from adapters.internvl import InternVLLocalChat


DEFAULT_SOURCE_UNDERSTANDING = (
    Path(__file__).resolve().parents[3]
    / "outputs"
    / "dataset_build"
    / "source_understanding"
    / "source_understanding.jsonl"
)
DEFAULT_ATTRIBUTE_GENERATION = (
    Path(__file__).resolve().parents[3]
    / "outputs"
    / "dataset_build"
    / "targets"
    / "attribute_generation.jsonl"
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


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run attribute edit-prompt generation."
    )
    parser.add_argument(
        "--source-understanding", type=Path, default=DEFAULT_SOURCE_UNDERSTANDING
    )
    parser.add_argument(
        "--attribute-generation", type=Path, default=DEFAULT_ATTRIBUTE_GENERATION
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--gpus", default=DEFAULT_GPUS)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--retries", type=int, default=DEFAULT_RETRIES)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Number of prompts to batch for inference (default: 1 = sequential).",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--print-prompt",
        default=None,
        help='Print the dynamic prompt for one target as "concept_id:attribute_type:target_attribute" and exit.',
    )
    return parser.parse_args(argv)


def _find_prompt_job(
    prompt_jobs: list[dict[str, object]], selector: str
) -> dict[str, object]:
    parts = selector.split(":")
    if len(parts) not in {3, 4}:
        raise core.AttributePromptGenerationError(
            '--print-prompt must use "concept_id:attribute_type:target_attribute" '
            'or "source_image_id:concept_id:attribute_type:target_attribute"'
        )
    source_image_id = None
    if len(parts) == 4:
        source_image_id, concept_id, attribute_type, target_attribute = parts
    else:
        concept_id, attribute_type, target_attribute = parts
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
            and target.get("attribute_type") == attribute_type
            and target.get("target_attribute") == target_attribute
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
        raise core.AttributePromptGenerationError(
            f"ambiguous concept_id for prompt target: {selector}{detail}"
        )
    raise core.AttributePromptGenerationError(f"prompt target not found: {selector}")


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    print(f"source-understanding: {args.source_understanding}")
    print(f"attribute-generation: {args.attribute_generation}")
    print(f"manifest: {args.manifest}")
    print(f"output-dir: {args.output_dir}")
    print(f"model-path: {args.model_path}")
    print(f"gpus: {args.gpus}")
    print(f"max-new-tokens: {args.max_new_tokens}")
    print(f"retries: {args.retries}")
    print(f"batch-size: {args.batch_size}")
    print(f"force: {args.force}")
    print(f"limit: {args.limit}")
    print(f"print-prompt: {args.print_prompt}")
    print("-" * 40)

    source_records = core.read_source_records(args.source_understanding)
    attribute_records = core.read_attribute_records(args.attribute_generation)
    manifest_records = core.read_manifest(args.manifest)
    prompt_jobs = core.build_attribute_prompt_jobs(
        source_records=source_records,
        attribute_records=attribute_records,
        manifest_records=manifest_records,
    )

    print(f"source records: {len(source_records)}")
    print(f"attribute records: {len(attribute_records)}")
    print(f"prompt jobs: {len(prompt_jobs)}")

    if args.print_prompt is not None:
        prompt_job = _find_prompt_job(prompt_jobs, args.print_prompt)
        print(core.build_attribute_prompt_generation_prompt(prompt_job))
        return 0

    canonical_path = args.output_dir / core.CANONICAL_FILENAME
    pending, skipped = core.prepare_prompt_jobs(
        prompt_jobs, canonical_path, force=args.force, limit=args.limit
    )
    print(f"skipped (already successful): {skipped}")
    print(f"pending: {len(pending)}")

    if not pending:
        print("Nothing to process.")
        return 0

    client = InternVLLocalChat(
        model_path=args.model_path, gpus=args.gpus, max_new_tokens=args.max_new_tokens
    )
    print("Preflight GPU and model...")
    estimate = client.preflight()
    print(f"  GPU estimate: {estimate}")
    print("Loading model (this may take a while)...")
    client.load()
    print("  Model loaded.")

    runtime_base = client.runtime_base()
    runtime = core.RuntimeConfig(
        backend=runtime_base["backend"],
        model=runtime_base["model"],
        gpus=list(runtime_base["gpus"]),
        max_new_tokens=args.max_new_tokens,
    )

    def infer_one(
        prompt_job: dict[str, object],
        validation_errors: list[str],
        previous_response: str | None,
    ) -> str:
        prompt = core.build_attribute_prompt_generation_prompt(
            prompt_job,
            validation_errors=validation_errors,
            previous_response=previous_response,
        )
        return client.chat_text(prompt)

    print(f"Running attribute prompt generation on {len(pending)} targets...")
    print("-" * 40)

    try:
        if args.batch_size > 1:
            from ..common.batch_runner import run_batched_inference

            summary = run_batched_inference(
                jobs=pending,
                build_prompt_fn=core.build_attribute_prompt_generation_prompt,
                parse_fn=core.parse_model_json,
                validate_fn=core.validate_attribute_prompt_record,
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
            )
        else:
            summary = core.run_attribute_prompt_generation_batch(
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

    print("-" * 40)
    print("Summary:")
    print(f"  total:     {summary.total}")
    print(f"  processed: {summary.processed}")
    print(f"  succeeded: {summary.succeeded}")
    print(f"  failed:    {summary.failed}")
    print(f"  skipped:   {summary.skipped}")

    return 0 if summary.failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
