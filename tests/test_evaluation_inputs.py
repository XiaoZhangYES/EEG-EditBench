from __future__ import annotations

from pathlib import Path

import numpy as np

from evaluation.inputs import load_embeddings, load_scores


def test_load_scores_preserves_declared_ids(tmp_path: Path) -> None:
    path = tmp_path / "scores.npz"
    np.savez(
        path,
        query_ids=np.asarray(["00002", "00001"]),
        image_ids=np.asarray(["b.jpg", "a.jpg"]),
        scores=np.asarray([[0.8, 0.2], [0.1, 0.9]]),
    )

    payload = load_scores(path)

    assert payload.query_ids == ("00002", "00001")
    assert payload.image_ids == ("b.jpg", "a.jpg")
    np.testing.assert_array_equal(payload.scores, [[0.8, 0.2], [0.1, 0.9]])


def test_load_embeddings_builds_cosine_scores(tmp_path: Path) -> None:
    path = tmp_path / "embeddings.npz"
    np.savez(
        path,
        query_ids=np.asarray(["00001", "00002"]),
        query_embeddings=np.asarray([[1.0, 0.0], [0.0, 1.0]]),
        image_ids=np.asarray(["a.jpg", "b.jpg"]),
        image_embeddings=np.asarray([[2.0, 0.0], [0.0, 3.0]]),
    )

    payload = load_embeddings(path, metric="cosine")

    np.testing.assert_allclose(payload.scores, np.eye(2))
