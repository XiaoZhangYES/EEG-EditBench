"""Run one EEG-EditBench evaluation from scores, embeddings, or a user model."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from adapters.loader import build_model_scores, load_adapter

from .inputs import ScorePayload, load_embeddings, load_scores
from .manifest import load_manifest
from .metrics import evaluate_score_matrix


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results.json"))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="input_type", required=True)

    scores = subparsers.add_parser(
        "scores", help="Evaluate a prepared scores.npz file."
    )
    _add_common_args(scores)
    scores.add_argument("--input", type=Path, required=True)

    embeddings = subparsers.add_parser(
        "embeddings", help="Compute scores from an embeddings.npz file."
    )
    _add_common_args(embeddings)
    embeddings.add_argument("--input", type=Path, required=True)
    embeddings.add_argument("--metric", choices=("cosine", "dot"), default="cosine")

    model = subparsers.add_parser(
        "model", help="Evaluate a model through a Python adapter."
    )
    _add_common_args(model)
    model.add_argument("--adapter", type=Path, required=True)
    model.add_argument("--adapter-config", type=Path, default=None)
    model.add_argument("--eeg-data", type=Path, required=True)
    model.add_argument(
        "--repository-root",
        type=Path,
        default=None,
        help="Root used to resolve manifest image paths. Defaults to the manifest's repository.",
    )
    return parser.parse_args(argv)


def _load_config(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    if not path.is_file():
        raise FileNotFoundError(f"adapter config does not exist: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("adapter config must be a JSON object")
    return payload


def _load_payload(args: argparse.Namespace, manifest: list[Any]) -> ScorePayload:
    if args.input_type == "scores":
        return load_scores(args.input)
    if args.input_type == "embeddings":
        return load_embeddings(args.input, metric=args.metric)
    repository_root = args.repository_root or args.manifest.resolve().parent.parent
    adapter = load_adapter(args.adapter, config=_load_config(args.adapter_config))
    return build_model_scores(
        adapter,
        manifest,
        repository_root=repository_root,
        eeg_data=args.eeg_data,
    )


def _percent(metric: dict[str, Any]) -> str:
    accuracy = metric["accuracy"]
    return "n/a" if accuracy is None else f"{float(accuracy) * 100.0:.2f}%"


def _print_results(result: dict[str, Any]) -> None:
    metrics = result["metrics"]
    print(f"200-way Original: {_percent(metrics['200way_original'])}")
    print(f"EP-Top1:          {_percent(metrics['ep_top1'])}")
    for family in ("identity", "attribute", "background", "removal", "overall"):
        print(f"2AFC {family:<10} {_percent(metrics['2afc'][family])}")


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = load_manifest(args.manifest)
    payload = _load_payload(args, manifest)
    result = evaluate_score_matrix(
        manifest,
        payload.query_ids,
        payload.image_ids,
        payload.scores,
    )
    result["input_type"] = args.input_type
    result["tie_policy"] = "ties_are_incorrect"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _print_results(result)
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
