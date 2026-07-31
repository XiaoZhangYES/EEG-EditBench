from __future__ import annotations

import numpy as np

from evaluation.manifest import ManifestRecord
from evaluation.metrics import evaluate_score_matrix


def _manifest() -> list[ManifestRecord]:
    return [
        ManifestRecord(
            "a1",
            "00001",
            "attribute",
            "data/images/c1/source.jpg",
            "data/images/c1/a.png",
        ),
        ManifestRecord(
            "a2",
            "00001",
            "removal",
            "data/images/c1/source.jpg",
            "data/images/c1/r.png",
        ),
        ManifestRecord(
            "b1",
            "00002",
            "replacement",
            "data/images/c2/source.jpg",
            "data/images/c2/i.png",
        ),
        ManifestRecord(
            "b2",
            "00002",
            "background",
            "data/images/c2/source.jpg",
            "data/images/c2/b.png",
        ),
    ]


def test_evaluate_score_matrix_returns_paper_metrics() -> None:
    query_ids = ["00001", "00002"]
    image_ids = [
        "data/images/c1/source.jpg",
        "data/images/c2/source.jpg",
        "data/images/c1/a.png",
        "data/images/c1/r.png",
        "data/images/c2/i.png",
        "data/images/c2/b.png",
    ]
    scores = np.asarray(
        [
            [0.90, 0.10, 0.80, 1.00, 0.20, 0.20],
            [0.20, 0.80, 0.10, 0.10, 0.70, 0.60],
        ]
    )

    result = evaluate_score_matrix(_manifest(), query_ids, image_ids, scores)

    assert result["counts"] == {
        "concepts": 2,
        "edits": 4,
        "edits_by_family": {
            "identity": 1,
            "attribute": 1,
            "background": 1,
            "removal": 1,
        },
    }
    metrics = result["metrics"]
    assert metrics["200way_original"]["accuracy"] == 1.0
    assert metrics["ep_top1"]["accuracy"] == 0.5
    assert metrics["2afc"]["identity"]["accuracy"] == 1.0
    assert metrics["2afc"]["attribute"]["accuracy"] == 1.0
    assert metrics["2afc"]["background"]["accuracy"] == 1.0
    assert metrics["2afc"]["removal"]["accuracy"] == 0.0
    assert metrics["2afc"]["overall"]["accuracy"] == 0.75


def test_ties_are_not_counted_as_correct() -> None:
    manifest = [
        ManifestRecord("a1", "00001", "attribute", "source.jpg", "edit.png"),
    ]
    result = evaluate_score_matrix(
        manifest,
        ["00001"],
        ["source.jpg", "edit.png"],
        np.asarray([[0.5, 0.5]]),
    )

    assert result["metrics"]["ep_top1"]["accuracy"] == 0.0
    assert result["metrics"]["2afc"]["attribute"]["accuracy"] == 0.0
