"""Derive the unique source-image manifest used by the construction pipeline."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path


def build_source_manifest(benchmark_manifest: Path, output: Path) -> int:
    sources: dict[str, dict[str, str]] = {}
    with benchmark_manifest.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            try:
                concept_id = str(record["concept_id"]).strip()
                raw_concept = str(record["raw_concept"]).strip()
                image_path = str(record["source_image_path"]).strip()
            except (KeyError, TypeError) as error:
                raise ValueError(
                    f"line {line_number}: invalid benchmark record"
                ) from error
            if not concept_id or not raw_concept or not image_path:
                raise ValueError(f"line {line_number}: source fields must be non-empty")
            candidate = {
                "concept_id": concept_id,
                "raw_concept": raw_concept,
                "image_path": image_path,
            }
            previous = sources.setdefault(concept_id, candidate)
            if previous != candidate:
                raise ValueError(
                    f"line {line_number}: conflicting source for {concept_id}"
                )

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for concept_id in sorted(sources):
            handle.write(
                json.dumps(sources[concept_id], ensure_ascii=False, sort_keys=True)
            )
            handle.write("\n")
    return len(sources)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark-manifest", type=Path, default=Path("manifests/eeg_editbench.jsonl")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("manifests/source_images.jsonl")
    )
    args = parser.parse_args(argv)
    count = build_source_manifest(args.benchmark_manifest, args.output)
    print(f"Wrote {count} source records to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
