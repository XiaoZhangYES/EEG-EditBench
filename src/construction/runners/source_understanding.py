#!/usr/bin/env python3
"""Source Understanding Batch Runner CLI.

Usage:
    python run_source_understanding.py \
        --manifest concept_manifest/concept_manifest_valid.jsonl \
        --output-dir source_understanding \
        --model-path OpenGVLab/InternVL3_5-38B \
        --gpus 0,1,2,3 \
        --max-new-tokens 512 \
        --max-tiles 8 \
        --retries 2
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .. import source_understanding as core
from ..common.runner_utils import (
    add_common_args,
    build_runtime,
    init_client,
    print_args,
    print_summary,
    smart_load_client,
)

DEFAULT_MANIFEST = (
    Path(__file__).resolve().parents[3] / "manifests" / "source_images.jsonl"
)
DEFAULT_OUTPUT_DIR = (
    Path(__file__).resolve().parents[3]
    / "outputs"
    / "dataset_build"
    / "source_understanding"
)
DEFAULT_MODEL_PATH = "OpenGVLab/InternVL3_5-38B"
DEFAULT_GPUS = "0,1,2,3"
DEFAULT_MAX_NEW_TOKENS = 512
DEFAULT_MAX_TILES = 8
DEFAULT_RETRIES = 2


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Source Understanding over a concept manifest."
    )
    parser.add_argument(
        "--source-understanding",
        type=Path,
        default=None,
        help="(unused, kept for CLI compat)",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    add_common_args(
        parser,
        default_model_path=DEFAULT_MODEL_PATH,
        default_gpus=DEFAULT_GPUS,
        default_max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
        default_retries=DEFAULT_RETRIES,
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Path to concept manifest JSONL",
    )
    parser.add_argument(
        "--max-tiles",
        type=int,
        default=DEFAULT_MAX_TILES,
        help="Max image tiles",
    )
    parser.add_argument(
        "--preprocess-workers",
        type=int,
        default=0,
        help="CPU image preprocessing worker count. 0 keeps the legacy serial path.",
    )
    parser.add_argument(
        "--preprocess-queue-depth",
        type=int,
        default=4,
        help="Maximum number of source images queued for CPU preprocessing.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    print_args(args)
    if args.preprocess_workers < 0:
        raise core.SourceUnderstandingError("preprocess-workers must be non-negative")
    if args.preprocess_workers > 0 and args.preprocess_queue_depth < 1:
        raise core.SourceUnderstandingError("preprocess-queue-depth must be >= 1")

    # 1. Read manifest
    print("Reading manifest...")
    manifest_records = core.read_manifest(args.manifest)
    print(f"  manifest records: {len(manifest_records)}")

    if args.print_prompt is not None:
        record = core.find_manifest_record_for_prompt(
            manifest_records, args.print_prompt
        )
        print(f"print-prompt: {args.print_prompt}")
        print(
            core.build_source_understanding_prompt(
                str(record["concept_id"]), str(record["raw_concept"])
            )
        )
        return 0

    # 2. Resume filtering
    canonical_path = args.output_dir / core.CANONICAL_FILENAME
    pending, skipped = core.prepare_run_records(
        manifest_records,
        canonical_path,
        force=args.force,
        limit=args.limit,
    )
    print(f"  skipped (already successful): {skipped}")
    print(f"  pending: {len(pending)}")

    if not pending:
        print("Nothing to process.")
        return 0

    # 3. Preflight GPU and model path
    print("Preflight GPU and model...")
    client = init_client(
        model_path=args.model_path,
        gpus=args.gpus,
        max_new_tokens=args.max_new_tokens,
        max_tiles=args.max_tiles,
    )
    smart_load_client(client)

    # 4. Build infer_one callable
    def infer_one(record: dict[str, object]) -> str:
        concept_id = record.get("concept_id", "")
        raw_concept = record.get("raw_concept", "")
        image_path = record.get("image_path", "")
        prompt = core.build_source_understanding_prompt(
            str(concept_id), str(raw_concept)
        )
        return client.chat_image(str(image_path), prompt)

    def preprocess_one(record: dict[str, object]):
        return client.preprocess_image(str(record.get("image_path", "")))

    def infer_preprocessed(record: dict[str, object], prepared_image) -> str:
        concept_id = record.get("concept_id", "")
        raw_concept = record.get("raw_concept", "")
        prompt = core.build_source_understanding_prompt(
            str(concept_id), str(raw_concept)
        )
        return client.chat_image_preprocessed(prepared_image, prompt)

    # 5. Build RuntimeConfig from client state
    runtime = build_runtime(
        client,
        max_new_tokens=args.max_new_tokens,
        max_tiles=args.max_tiles,
    )

    # 6. Run batch
    print(f"Running source understanding on {len(pending)} records...")
    print("-" * 40)

    try:
        summary = core.run_source_understanding_batch(
            pending,
            infer_one=infer_one,
            output_dir=args.output_dir,
            runtime=runtime,
            retries=args.retries,
            overwrite_output=args.force,
            preprocess_one=preprocess_one,
            infer_preprocessed=infer_preprocessed,
            preprocess_workers=args.preprocess_workers,
            preprocess_queue_depth=args.preprocess_queue_depth,
        )
    except KeyboardInterrupt:
        print("\nInterrupted. Already-flushed JSONL records are preserved.")
        return 130

    # 7. Print summary
    print_summary(summary)

    return 0 if summary.failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
