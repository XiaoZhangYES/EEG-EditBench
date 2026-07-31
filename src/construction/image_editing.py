"""Generate edited benchmark images from the four prompt JSONL files."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping


EDIT_TYPES = ("attribute", "replacement", "background", "removal")
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class DatasetPaths:
    concept_dir: Path
    source_copy_path: Path
    output_path: Path


@dataclass(frozen=True)
class LoadedPipeline:
    pipe: Any
    torch: Any
    device: str
    dtype: Any
    cpu_offload_enabled: bool


def default_prompt_jsonl(edit_type: str) -> Path:
    return (
        REPOSITORY_ROOT
        / "outputs"
        / "dataset_build"
        / "edit_prompts"
        / f"{edit_type}_prompt_generation.jsonl"
    )


def default_source_understanding() -> Path:
    return (
        REPOSITORY_ROOT
        / "outputs"
        / "dataset_build"
        / "source_understanding"
        / "source_understanding.jsonl"
    )


def default_concept_manifest() -> Path:
    return REPOSITORY_ROOT / "manifests" / "source_images.jsonl"


def default_output_root() -> Path:
    return REPOSITORY_ROOT / "outputs" / "dataset_build" / "images"


def default_model_dir() -> Path:
    return Path(os.environ.get("FLUX_MODEL_PATH", "models/FLUX.2-klein-9B"))


def default_run_id() -> str:
    return f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_flux2_klein9b_seed0_steps4"


def slugify(value: object) -> str:
    text = str(value).strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "unknown"


def require_string(record: Mapping[str, Any], key: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string")
    return value


def optional_string(record: Mapping[str, Any], key: str) -> str | None:
    value = record.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string when present")
    return value


def _require_target_string(
    target: Mapping[str, Any], key: str, *, concept_id: str
) -> str:
    value = target.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"target.{key} must be a non-empty string for {concept_id}")
    return value


def validate_prompt_record(
    record: Mapping[str, Any], expected_edit_type: str | None = None
) -> dict[str, Any]:
    concept_id = require_string(record, "concept_id")
    image_path = require_string(record, "image_path")
    raw_concept = require_string(record, "raw_concept")
    edit_type = require_string(record, "edit_type")
    if edit_type not in EDIT_TYPES:
        raise ValueError(f"unsupported edit_type for {concept_id}: {edit_type}")
    if expected_edit_type is not None and edit_type != expected_edit_type:
        raise ValueError(
            f"expected edit_type {expected_edit_type} for {concept_id}, got {edit_type}"
        )
    edit_prompt = require_string(record, "edit_prompt")

    target = record.get("target")
    if not isinstance(target, Mapping):
        raise ValueError(f"target must be a JSON object for {concept_id}")

    if edit_type == "attribute":
        validated_target = {
            "attribute_type": _require_target_string(
                target, "attribute_type", concept_id=concept_id
            ),
            "target_attribute": _require_target_string(
                target, "target_attribute", concept_id=concept_id
            ),
        }
    elif edit_type == "replacement":
        validated_target = {
            "distance_level": _require_target_string(
                target, "distance_level", concept_id=concept_id
            ),
            "target_concept": _require_target_string(
                target, "target_concept", concept_id=concept_id
            ),
        }
        target_image_path = optional_string(target, "target_image_path")
        if target_image_path is not None:
            validated_target["target_image_path"] = target_image_path
    elif edit_type == "background":
        validated_target = {
            "target_scene": _require_target_string(
                target, "target_scene", concept_id=concept_id
            ),
        }
    else:
        validated_target = {
            "removal_target": _require_target_string(
                target, "removal_target", concept_id=concept_id
            ),
            "fill_strategy": _require_target_string(
                target, "fill_strategy", concept_id=concept_id
            ),
        }

    validated = {
        "concept_id": concept_id,
        "image_path": image_path,
        "raw_concept": raw_concept,
        "edit_type": edit_type,
        "target": validated_target,
        "edit_prompt": edit_prompt,
    }
    source_image_id = optional_string(record, "source_image_id")
    if source_image_id is not None:
        validated["source_image_id"] = source_image_id
    schema_version = optional_string(record, "schema_version")
    conditioning_mode = optional_string(record, "conditioning_mode")
    if schema_version is not None:
        validated["schema_version"] = schema_version
    if conditioning_mode is not None:
        if conditioning_mode != "source-only":
            raise ValueError(
                f"only source-only conditioning is supported for dataset generation: {conditioning_mode}"
            )
        validated["conditioning_mode"] = conditioning_mode
    return validated


def read_jsonl(path: Path, edit_type: str) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"{edit_type} prompt JSONL does not exist: {path}")
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{path}:{line_number}: invalid JSON: {error.msg}"
                ) from error
            if not isinstance(parsed, Mapping):
                raise ValueError(f"{path}:{line_number}: JSONL line must be an object")
            try:
                records.append(validate_prompt_record(parsed, edit_type))
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
    return records


def read_prompt_groups(
    paths_by_type: Mapping[str, Path],
) -> dict[str, list[dict[str, Any]]]:
    return {
        edit_type: read_jsonl(paths_by_type[edit_type], edit_type)
        for edit_type in EDIT_TYPES
    }


def edit_descriptor(record: Mapping[str, Any]) -> str:
    edit_type = require_string(record, "edit_type")
    target = record.get("target")
    if not isinstance(target, Mapping):
        raise ValueError("record target must be a JSON object")
    if edit_type == "attribute":
        return "_".join(
            [
                slugify(require_string(target, "attribute_type")),
                slugify(require_string(target, "target_attribute")),
            ]
        )
    if edit_type == "replacement":
        return "_".join(
            [
                slugify(require_string(target, "distance_level")),
                slugify(require_string(target, "target_concept")),
            ]
        )
    if edit_type == "background":
        return slugify(require_string(target, "target_scene"))
    if edit_type == "removal":
        return "remove_main_object"
    raise ValueError(f"unsupported edit_type: {edit_type}")


def output_source_stem(record: Mapping[str, Any], source_path: Path) -> str:
    source_image_id = record.get("source_image_id")
    if isinstance(source_image_id, str) and source_image_id.strip():
        return slugify(source_image_id)
    return source_path.stem


def build_dataset_paths(
    record: Mapping[str, Any], *, dataset_root: Path
) -> DatasetPaths:
    source_path = Path(require_string(record, "image_path"))
    concept_dir = dataset_root / source_path.parent.name
    source_copy_path = concept_dir / source_path.name
    output_path = (
        concept_dir
        / require_string(record, "edit_type")
        / f"{output_source_stem(record, source_path)}__{edit_descriptor(record)}.png"
    )
    return DatasetPaths(
        concept_dir=concept_dir,
        source_copy_path=source_copy_path,
        output_path=output_path,
    )


def flatten_records(
    records_by_type: Mapping[str, list[dict[str, Any]]], *, limit: int | None
) -> list[dict[str, Any]]:
    if limit is not None and limit < 0:
        raise ValueError("limit must be non-negative")
    if limit is None:
        return [
            record
            for edit_type in EDIT_TYPES
            for record in records_by_type.get(edit_type, [])
        ]

    selected: list[dict[str, Any]] = []
    max_len = max(
        (len(records_by_type.get(edit_type, [])) for edit_type in EDIT_TYPES), default=0
    )
    for index in range(max_len):
        for edit_type in EDIT_TYPES:
            records = records_by_type.get(edit_type, [])
            if index < len(records):
                selected.append(records[index])
                if len(selected) >= limit:
                    return selected
    return selected


def shard_records(
    records: list[dict[str, Any]], *, num_shards: int, shard_index: int
) -> list[dict[str, Any]]:
    if num_shards < 1:
        raise ValueError("num_shards must be at least 1")
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError("shard_index must be between 0 and num_shards - 1")
    if num_shards == 1:
        return list(records)
    return [
        record
        for index, record in enumerate(records)
        if index % num_shards == shard_index
    ]


def prepare_records(
    records: list[dict[str, Any]],
    *,
    dataset_root: Path,
    force: bool,
    limit: int | None,
) -> tuple[list[dict[str, Any]], int]:
    if limit is not None and limit < 0:
        raise ValueError("limit must be non-negative")

    pending: list[dict[str, Any]] = []
    skipped = 0
    for record in records:
        paths = build_dataset_paths(record, dataset_root=dataset_root)
        if paths.output_path.exists() and not force:
            skipped += 1
            continue
        pending.append(record)
        if limit is not None and len(pending) >= limit:
            break
    return pending, skipped


def append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(dict(payload), ensure_ascii=False, separators=(",", ":"))
        )
        handle.write("\n")
        handle.flush()


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(dict(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def copy_if_needed(source: Path, destination: Path, *, force: bool) -> bool:
    if destination.exists() and not force:
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return True


def copy_provenance_json(
    *,
    dataset_root: Path,
    prompt_paths: Mapping[str, Path],
    source_understanding: Path,
    concept_manifest: Path,
    force: bool,
) -> list[Path]:
    copied: list[Path] = []
    json_dir = dataset_root / "json"
    for path in (
        concept_manifest,
        source_understanding,
        prompt_paths["attribute"],
        prompt_paths["replacement"],
        prompt_paths["background"],
        prompt_paths["removal"],
    ):
        if not path.exists():
            raise FileNotFoundError(f"provenance JSONL does not exist: {path}")
        destination = json_dir / path.name
        copy_if_needed(path, destination, force=force)
        copied.append(destination)
    return copied


def load_reference_images(
    paths: Iterable[Path],
) -> tuple[list[Any], list[dict[str, object]]]:
    from PIL import Image, ImageOps

    images: list[Any] = []
    metadata: list[dict[str, object]] = []
    for path in paths:
        resolved = path.resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"image does not exist: {resolved}")
        with Image.open(resolved) as img:
            image = ImageOps.exif_transpose(img).convert("RGB")
            images.append(image)
            metadata.append(
                {"path": str(resolved), "width": image.width, "height": image.height}
            )
    return images, metadata


def source_image_id_payload(record: Mapping[str, Any]) -> dict[str, str]:
    source_image_id = record.get("source_image_id")
    if isinstance(source_image_id, str) and source_image_id.strip():
        return {"source_image_id": source_image_id}
    return {}


def resolve_device(device_name: str, torch: Any) -> str:
    if device_name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return device_name


def resolve_dtype(dtype_name: str, torch: Any) -> Any:
    if dtype_name == "bfloat16":
        return torch.bfloat16
    if dtype_name == "float16":
        return torch.float16
    if dtype_name == "float32":
        return torch.float32
    if not torch.cuda.is_available():
        return torch.float32
    major, _minor = torch.cuda.get_device_capability(0)
    if major >= 8:
        return torch.bfloat16
    return torch.float16


def load_flux_pipeline(
    *,
    model_dir: Path,
    device_name: str,
    dtype_name: str,
    cpu_offload: bool,
) -> LoadedPipeline:
    import torch
    from diffusers import Flux2KleinPipeline

    model_dir = model_dir.resolve()
    if not model_dir.exists():
        raise FileNotFoundError(f"model directory does not exist: {model_dir}")

    device = resolve_device(device_name, torch)
    dtype = resolve_dtype(dtype_name, torch)
    cpu_offload_enabled = bool(cpu_offload and device == "cuda")

    print(f"Loading model from {model_dir}")
    print(f"Using device={device}, dtype={dtype}, cpu_offload={cpu_offload_enabled}")
    pipe = Flux2KleinPipeline.from_pretrained(str(model_dir), torch_dtype=dtype)
    if cpu_offload_enabled:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)
    return LoadedPipeline(
        pipe=pipe,
        torch=torch,
        device=device,
        dtype=dtype,
        cpu_offload_enabled=cpu_offload_enabled,
    )


def run_one_record(
    record: Mapping[str, Any],
    *,
    paths: DatasetPaths,
    loaded: LoadedPipeline,
    args: argparse.Namespace,
) -> tuple[Path, dict[str, Any]]:
    started_at = time.monotonic()
    copy_if_needed(
        Path(require_string(record, "image_path")), paths.source_copy_path, force=False
    )
    reference_images, input_metadata = load_reference_images(
        [Path(require_string(record, "image_path"))]
    )

    generator = loaded.torch.Generator(device=loaded.device).manual_seed(args.seed)
    result = loaded.pipe(
        image=reference_images,
        prompt=require_string(record, "edit_prompt"),
        height=args.height,
        width=args.width,
        guidance_scale=args.guidance_scale,
        num_inference_steps=args.steps,
        num_images_per_prompt=1,
        generator=generator,
        max_sequence_length=args.max_sequence_length,
        text_encoder_out_layers=tuple(args.text_encoder_out_layers),
    )

    paths.output_path.parent.mkdir(parents=True, exist_ok=True)
    result.images[0].save(paths.output_path)
    elapsed_seconds = time.monotonic() - started_at
    metadata = {
        "concept_id": record["concept_id"],
        **source_image_id_payload(record),
        "raw_concept": record["raw_concept"],
        "edit_type": record["edit_type"],
        "target": dict(record["target"]),
        "source_image_path": record["image_path"],
        "source_copy_path": str(paths.source_copy_path),
        "edited_image_path": str(paths.output_path),
        "edit_prompt": record["edit_prompt"],
        "input_images": input_metadata,
        "seed": args.seed,
        "steps": args.steps,
        "guidance_scale": args.guidance_scale,
        "height": args.height,
        "width": args.width,
        "device": loaded.device,
        "dtype": str(loaded.dtype),
        "cpu_offload": loaded.cpu_offload_enabled,
        "max_sequence_length": args.max_sequence_length,
        "text_encoder_out_layers": list(args.text_encoder_out_layers),
        "elapsed_seconds": round(elapsed_seconds, 6),
    }
    return paths.output_path, metadata


def result_record(
    record: Mapping[str, Any],
    *,
    status: str,
    output_path: Path | None,
    error: str | None,
    elapsed_seconds: float,
    args: argparse.Namespace,
) -> dict[str, Any]:
    return {
        "status": status,
        "concept_id": record["concept_id"],
        **source_image_id_payload(record),
        "raw_concept": record["raw_concept"],
        "edit_type": record["edit_type"],
        "target": dict(record["target"]),
        "source_image_path": record["image_path"],
        "edited_image_path": str(output_path) if output_path is not None else None,
        "edit_prompt": record["edit_prompt"],
        "seed": args.seed,
        "steps": args.steps,
        "guidance_scale": args.guidance_scale,
        "error": error,
        "elapsed_seconds": round(elapsed_seconds, 6),
    }


def build_run_config(
    args: argparse.Namespace, prompt_paths: Mapping[str, Path], *, run_dir: Path
) -> dict[str, Any]:
    return {
        "output_root": str(args.output_root.resolve()),
        "run_id": args.run_id,
        "run_dir": str(run_dir.resolve()),
        "prompt_jsonl": {
            edit_type: str(path.resolve()) for edit_type, path in prompt_paths.items()
        },
        "source_understanding": str(args.source_understanding.resolve()),
        "concept_manifest": str(args.concept_manifest.resolve()),
        "model_dir": str(args.model_dir.resolve()),
        "limit": args.limit,
        "seed": args.seed,
        "steps": args.steps,
        "guidance_scale": args.guidance_scale,
        "height": args.height,
        "width": args.width,
        "device": args.device,
        "dtype": args.dtype,
        "cpu_offload": args.cpu_offload,
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "max_sequence_length": args.max_sequence_length,
        "text_encoder_out_layers": list(args.text_encoder_out_layers),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate source-shaped object-edit dataset images from prompt JSONL files."
    )
    parser.add_argument(
        "--attribute-jsonl", type=Path, default=default_prompt_jsonl("attribute")
    )
    parser.add_argument(
        "--replacement-jsonl", type=Path, default=default_prompt_jsonl("replacement")
    )
    parser.add_argument(
        "--background-jsonl", type=Path, default=default_prompt_jsonl("background")
    )
    parser.add_argument(
        "--removal-jsonl", type=Path, default=default_prompt_jsonl("removal")
    )
    parser.add_argument(
        "--source-understanding", type=Path, default=default_source_understanding()
    )
    parser.add_argument(
        "--concept-manifest", type=Path, default=default_concept_manifest()
    )
    parser.add_argument("--output-root", type=Path, default=default_output_root())
    parser.add_argument(
        "--run-id", default=None, help="Run log directory name under output-root/logs."
    )
    parser.add_argument("--model-dir", type=Path, default=default_model_dir())
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--dtype", choices=["auto", "bfloat16", "float16", "float32"], default="auto"
    )
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--max-sequence-length", type=int, default=512)
    parser.add_argument(
        "--text-encoder-out-layers", type=int, nargs="+", default=[9, 18, 27]
    )
    parser.add_argument("--cpu-offload", dest="cpu_offload", action="store_true")
    parser.add_argument("--no-cpu-offload", dest="cpu_offload", action="store_false")
    parser.set_defaults(cpu_offload=True)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate edited images even if output PNG exists.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Total number of pending records to run.",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Split planned records into this many stable shards.",
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=0,
        help="Run only this zero-based shard index.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned records without loading the model.",
    )
    args = parser.parse_args(argv)
    if args.num_shards < 1:
        parser.error("--num-shards must be at least 1")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        parser.error("--shard-index must be between 0 and --num-shards - 1")
    if args.run_id is None:
        args.run_id = default_run_id()
    return args


def prompt_paths_from_args(args: argparse.Namespace) -> dict[str, Path]:
    return {
        "attribute": args.attribute_jsonl,
        "replacement": args.replacement_jsonl,
        "background": args.background_jsonl,
        "removal": args.removal_jsonl,
    }


def print_plan(
    records: list[Mapping[str, Any]], *, skipped: int, dataset_root: Path
) -> None:
    print(f"output-root: {dataset_root}")
    print(f"skipped existing outputs: {skipped}")
    print(f"pending records: {len(records)}")
    for index, record in enumerate(records, start=1):
        paths = build_dataset_paths(record, dataset_root=dataset_root)
        print(
            f"{index:04d} {record['edit_type']} {record['concept_id']} {record['raw_concept']} "
            f"| {edit_descriptor(record)} | {paths.output_path}"
        )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    prompt_paths = prompt_paths_from_args(args)
    dataset_root = args.output_root.resolve()
    run_dir = dataset_root / "logs" / args.run_id
    results_path = run_dir / "results.jsonl"
    failures_path = run_dir / "failures.jsonl"

    try:
        records_by_type = read_prompt_groups(prompt_paths)
        planned = flatten_records(records_by_type, limit=args.limit)
        planned = shard_records(
            planned, num_shards=args.num_shards, shard_index=args.shard_index
        )
        records, skipped = prepare_records(
            planned,
            dataset_root=dataset_root,
            force=args.force,
            limit=None,
        )
    except Exception as error:
        print(f"Input error: {error}", file=sys.stderr)
        return 2

    print_plan(records, skipped=skipped, dataset_root=dataset_root)
    if args.dry_run:
        return 0
    if not records:
        print("Nothing to process.")
        return 0

    try:
        copy_provenance_json(
            dataset_root=dataset_root,
            prompt_paths=prompt_paths,
            source_understanding=args.source_understanding,
            concept_manifest=args.concept_manifest,
            force=args.force,
        )
        write_json(
            run_dir / "run_config.json",
            build_run_config(args, prompt_paths, run_dir=run_dir),
        )
    except Exception as error:
        print(f"Setup error: {error}", file=sys.stderr)
        return 2

    loaded = load_flux_pipeline(
        model_dir=args.model_dir,
        device_name=args.device,
        dtype_name=args.dtype,
        cpu_offload=args.cpu_offload,
    )

    succeeded = 0
    failed = 0
    for index, record in enumerate(records, start=1):
        paths = build_dataset_paths(record, dataset_root=dataset_root)
        print(
            f"[{index}/{len(records)}] {record['edit_type']} {record['concept_id']} {edit_descriptor(record)}"
        )
        started_at = time.monotonic()
        try:
            output_path, _metadata = run_one_record(
                record, paths=paths, loaded=loaded, args=args
            )
        except KeyboardInterrupt:
            print(
                "\nInterrupted. Already-written outputs and JSONL rows are preserved."
            )
            return 130
        except Exception as error:
            failed += 1
            elapsed_seconds = time.monotonic() - started_at
            payload = result_record(
                record,
                status="failure",
                output_path=None,
                error=str(error),
                elapsed_seconds=elapsed_seconds,
                args=args,
            )
            append_jsonl(results_path, payload)
            append_jsonl(failures_path, payload)
            print(f"  FAILED: {error}")
            continue

        succeeded += 1
        elapsed_seconds = time.monotonic() - started_at
        append_jsonl(
            results_path,
            result_record(
                record,
                status="success",
                output_path=output_path,
                error=None,
                elapsed_seconds=elapsed_seconds,
                args=args,
            ),
        )
        print(f"  saved: {output_path}")

    print("-" * 40)
    print("Summary:")
    print(f"  processed: {len(records)}")
    print(f"  succeeded: {succeeded}")
    print(f"  failed:    {failed}")
    print(f"  skipped:   {skipped}")
    print(f"  output-root: {dataset_root}")
    print(f"  run-dir:     {run_dir}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
