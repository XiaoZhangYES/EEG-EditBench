"""Build filtered image directories after VLM and human quality review."""

from __future__ import annotations

import argparse
from pathlib import Path

from .filter import build_all_filtered_splits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-dataset-dir", type=Path, default=Path("outputs/dataset_build/images")
    )
    parser.add_argument(
        "--quality-dir",
        type=Path,
        default=Path("outputs/dataset_build/quality_control"),
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path("outputs/dataset_build/filtered")
    )
    args = parser.parse_args(argv)
    results = build_all_filtered_splits(
        raw_dataset_dir=args.raw_dataset_dir,
        quality_dir=args.quality_dir,
        output_root=args.output_root,
    )
    for result in results:
        print(
            f"{result.split_name}: included={result.included_count} output={result.output_dir}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
