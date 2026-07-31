"""Read score matrices or convert embeddings into score matrices."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ScorePayload:
    query_ids: tuple[str, ...]
    image_ids: tuple[str, ...]
    scores: np.ndarray


def _text_ids(value: np.ndarray, *, name: str) -> tuple[str, ...]:
    array = np.asarray(value)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    ids = tuple(str(item) for item in array.tolist())
    if any(not item for item in ids):
        raise ValueError(f"{name} contains an empty identifier")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{name} contains duplicate identifiers")
    return ids


def _matrix(value: np.ndarray, *, name: str) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional matrix")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} contains non-finite values")
    return matrix


def make_score_payload(
    query_ids: np.ndarray, image_ids: np.ndarray, scores: np.ndarray
) -> ScorePayload:
    queries = _text_ids(query_ids, name="query_ids")
    images = _text_ids(image_ids, name="image_ids")
    score_matrix = _matrix(scores, name="scores")
    expected_shape = (len(queries), len(images))
    if score_matrix.shape != expected_shape:
        raise ValueError(
            f"scores shape {score_matrix.shape} does not match IDs {expected_shape}"
        )
    return ScorePayload(queries, images, score_matrix)


def load_scores(path: Path) -> ScorePayload:
    if not path.is_file():
        raise FileNotFoundError(f"score file does not exist: {path}")
    with np.load(path, allow_pickle=False) as data:
        required = {"query_ids", "image_ids", "scores"}
        missing = sorted(required - set(data.files))
        if missing:
            raise ValueError(f"score file is missing arrays: {', '.join(missing)}")
        return make_score_payload(data["query_ids"], data["image_ids"], data["scores"])


def load_embeddings(path: Path, *, metric: str) -> ScorePayload:
    if not path.is_file():
        raise FileNotFoundError(f"embedding file does not exist: {path}")
    with np.load(path, allow_pickle=False) as data:
        required = {"query_ids", "query_embeddings", "image_ids", "image_embeddings"}
        missing = sorted(required - set(data.files))
        if missing:
            raise ValueError(f"embedding file is missing arrays: {', '.join(missing)}")
        query_ids = _text_ids(data["query_ids"], name="query_ids")
        image_ids = _text_ids(data["image_ids"], name="image_ids")
        queries = _matrix(data["query_embeddings"], name="query_embeddings")
        images = _matrix(data["image_embeddings"], name="image_embeddings")

    if queries.shape[0] != len(query_ids):
        raise ValueError("query_embeddings row count does not match query_ids")
    if images.shape[0] != len(image_ids):
        raise ValueError("image_embeddings row count does not match image_ids")
    if queries.shape[1] != images.shape[1]:
        raise ValueError("query and image embedding dimensions differ")

    normalized_metric = metric.strip().lower()
    if normalized_metric == "dot":
        scores = queries @ images.T
    elif normalized_metric == "cosine":
        query_norms = np.linalg.norm(queries, axis=1, keepdims=True)
        image_norms = np.linalg.norm(images, axis=1, keepdims=True)
        if np.any(query_norms == 0.0) or np.any(image_norms == 0.0):
            raise ValueError("cosine similarity does not accept zero-length embeddings")
        scores = (queries / query_norms) @ (images / image_norms).T
    else:
        raise ValueError(f"unsupported embedding metric: {metric}; use cosine or dot")
    return ScorePayload(query_ids, image_ids, scores)
