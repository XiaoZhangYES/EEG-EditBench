"""Load a user model adapter and convert its outputs into standard scores."""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from evaluation.inputs import ScorePayload, make_score_payload
from evaluation.manifest import ManifestRecord


REQUIRED_METHODS = ("encode_eeg", "encode_images", "score_matrix")


def load_adapter(path: Path, *, config: Mapping[str, Any]) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"adapter file does not exist: {path}")
    module_name = "_eeg_editbench_user_adapter"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load adapter module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(module_name, None)

    factory = getattr(module, "create_adapter", None)
    if not callable(factory):
        raise TypeError("adapter file must define create_adapter(config)")
    adapter = factory(dict(config))
    missing = [
        name for name in REQUIRED_METHODS if not callable(getattr(adapter, name, None))
    ]
    if missing:
        raise TypeError(f"adapter is missing methods: {', '.join(missing)}")
    return adapter


def _unique_image_ids(manifest: Sequence[ManifestRecord]) -> tuple[str, ...]:
    source_by_concept: dict[str, str] = {}
    for record in manifest:
        previous = source_by_concept.setdefault(
            record.concept_id, record.source_image_path
        )
        if previous != record.source_image_path:
            raise ValueError(
                f"concept {record.concept_id} has more than one source image"
            )
    ordered = [source_by_concept[key] for key in sorted(source_by_concept)]
    ordered.extend(record.edited_image_path for record in manifest)
    return tuple(dict.fromkeys(ordered))


def _resolve_image(repository_root: Path, image_id: str) -> Path:
    relative = Path(image_id)
    if relative.is_absolute():
        raise ValueError(f"manifest image path must be relative: {image_id}")
    root = repository_root.resolve()
    resolved = (root / relative).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as error:
        raise ValueError(
            f"manifest image path leaves repository root: {image_id}"
        ) from error
    if not resolved.is_file():
        raise FileNotFoundError(f"image does not exist: {resolved}")
    return resolved


def _embedding_matrix(value: Any, *, name: str, expected_rows: int) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"adapter {name} must return a two-dimensional matrix")
    if matrix.shape[0] != expected_rows:
        raise ValueError(
            f"adapter {name} returned {matrix.shape[0]} rows; expected {expected_rows}"
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"adapter {name} returned non-finite values")
    return matrix


def build_model_scores(
    adapter: Any,
    manifest: Sequence[ManifestRecord],
    *,
    repository_root: Path,
    eeg_data: Path,
) -> ScorePayload:
    if not eeg_data.exists():
        raise FileNotFoundError(f"EEG data path does not exist: {eeg_data}")
    query_ids = tuple(sorted({record.concept_id for record in manifest}))
    image_ids = _unique_image_ids(manifest)
    image_paths = [_resolve_image(repository_root, image_id) for image_id in image_ids]

    query_embeddings = _embedding_matrix(
        adapter.encode_eeg(eeg_data, list(query_ids)),
        name="encode_eeg",
        expected_rows=len(query_ids),
    )
    image_embeddings = _embedding_matrix(
        adapter.encode_images(image_paths),
        name="encode_images",
        expected_rows=len(image_ids),
    )
    scores = adapter.score_matrix(query_embeddings, image_embeddings)
    return make_score_payload(
        np.asarray(query_ids),
        np.asarray(image_ids),
        np.asarray(scores),
    )
