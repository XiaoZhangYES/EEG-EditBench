#!/usr/bin/env python3
"""Edit-quality check runner using one edited image plus the edit prompt."""

from __future__ import annotations

import argparse
from pathlib import Path

from ..common.pipeline_common import BatchSummary, RuntimeConfig
from ..common.runner_utils import init_client, print_summary
from ..quality_control import review as core


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MANIFEST = (
    REPOSITORY_ROOT
    / "outputs"
    / "dataset_build"
    / "manifests"
    / "object_edit_manifest_all.jsonl"
)
DEFAULT_OUTPUT_DIR = REPOSITORY_ROOT / "outputs" / "dataset_build" / "quality_control"
DEFAULT_MODEL_PATH = "OpenGVLab/InternVL3_5-38B"
DEFAULT_GPUS = "0,1,2,3"
DEFAULT_MAX_NEW_TOKENS = 512
DEFAULT_MAX_TILES = 12
DEFAULT_RETRIES = 2
DEFAULT_PASS_SAMPLE_RATE = 0.10
DEFAULT_SEED = 20260701


def _absolutize_manifest_paths(
    records: list[dict[str, object]], *, base_dir: Path
) -> list[dict[str, object]]:
    normalized: list[dict[str, object]] = []
    for record in records:
        copy = dict(record)
        for key in ("source_image_path", "edited_image_path"):
            value = copy.get(key)
            if isinstance(value, str) and value.strip():
                path = Path(value)
                if not path.is_absolute():
                    copy[key] = str((base_dir / path).resolve())
        normalized.append(copy)
    return normalized


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run VLM quality screening for object-edit images."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--gpus", default=DEFAULT_GPUS)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--max-tiles", type=int, default=DEFAULT_MAX_TILES)
    parser.add_argument("--retries", type=int, default=DEFAULT_RETRIES)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--pass-sample-rate", type=float, default=DEFAULT_PASS_SAMPLE_RATE
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--print-prompt",
        default=None,
        help="Print the VLM quality-check prompt for one record_id and exit.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    print(f"manifest: {args.manifest}")
    print(f"output-dir: {args.output_dir}")
    print(f"model-path: {args.model_path}")
    print(f"gpus: {args.gpus}")
    print(f"max-new-tokens: {args.max_new_tokens}")
    print(f"max-tiles: {args.max_tiles}")
    print(f"retries: {args.retries}")
    print(f"limit: {args.limit}")
    print(f"force: {args.force}")
    print(f"pass-sample-rate: {args.pass_sample_rate}")
    print(f"seed: {args.seed}")
    print(f"print-prompt: {args.print_prompt}")
    print("-" * 40)

    manifest_records = _absolutize_manifest_paths(
        core.read_manifest(args.manifest),
        base_dir=REPOSITORY_ROOT,
    )
    print(f"manifest records: {len(manifest_records)}")

    if args.print_prompt is not None:
        record = core.find_manifest_record(manifest_records, args.print_prompt)
        print(core.build_quality_prompt(record))
        return 0

    canonical_path = args.output_dir / core.CANONICAL_FILENAME
    pending, skipped = core.prepare_quality_jobs(
        manifest_records,
        canonical_path,
        force=args.force,
        limit=args.limit,
    )
    print(f"skipped (already successful): {skipped}")
    print(f"pending: {len(pending)}")

    if pending:
        needs_model = any(
            Path(str(record["edited_image_path"])).exists() for record in pending
        )
        if needs_model:
            client = init_client(
                model_path=args.model_path,
                gpus=args.gpus,
                max_new_tokens=args.max_new_tokens,
                max_tiles=args.max_tiles,
            )
            print("Preflight GPU and model...")
            estimate = client.preflight()
            print(f"  GPU estimate: {estimate}")
            print("Loading model (this may take a while)...")
            client.load()
            print("  Model loaded.")

            runtime_base = client.runtime_base()
            runtime = RuntimeConfig(
                backend=runtime_base["backend"],
                model=runtime_base["model"],
                gpus=list(runtime_base["gpus"]),
                max_new_tokens=args.max_new_tokens,
                max_tiles=args.max_tiles,
            )

            def infer_one(record: dict[str, object]) -> str:
                prompt = core.build_quality_prompt(record)
                return client.chat_image(str(record["edited_image_path"]), prompt)
        else:
            print(
                "No existing edited images in pending records; recording deterministic failures."
            )
            runtime = RuntimeConfig(
                backend="deterministic",
                model="missing-image-precheck",
                gpus=[],
                max_new_tokens=0,
                max_tiles=args.max_tiles,
            )

            def infer_one(_record: dict[str, object]) -> str:
                raise core.EditQualityCheckError(
                    "missing-image precheck should handle this record"
                )

        print(f"Running edit-quality VLM screening on {len(pending)} images...")
        print("-" * 40)
        try:
            summary = core.run_edit_quality_check_batch(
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
    else:
        print("Nothing to process.")
        summary = BatchSummary(
            total=0, processed=0, succeeded=0, failed=0, skipped=skipped
        )

    print("-" * 40)
    print_summary(summary)

    vlm_records = core.read_jsonl(canonical_path)
    review_records = core.write_review_artifacts(
        vlm_records,
        args.output_dir,
        pass_sample_rate=args.pass_sample_rate,
        seed=args.seed,
    )
    print("-" * 40)
    print(f"Wrote VLM results: {canonical_path}")
    print(f"Wrote VLM CSV: {args.output_dir / core.CSV_FILENAME}")
    print(
        f"Wrote human review manifest: {args.output_dir / core.HUMAN_REVIEW_MANIFEST_FILENAME}"
    )
    print(
        f"Wrote human annotation template: {args.output_dir / core.HUMAN_ANNOTATION_TEMPLATE_FILENAME}"
    )
    print(
        "Wrote human review HTML: "
        f"{args.output_dir / core.HUMAN_REVIEW_DIRNAME / core.HUMAN_REVIEW_INDEX_FILENAME}"
    )
    print(f"Human review samples: {len(review_records)}")

    return 0 if summary.failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
