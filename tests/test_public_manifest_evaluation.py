from __future__ import annotations

from pathlib import Path

import numpy as np

from evaluation.manifest import load_manifest
from evaluation.metrics import evaluate_score_matrix


def test_public_manifest_runs_through_complete_evaluation() -> None:
    repository_root = Path(__file__).resolve().parents[1]
    manifest = load_manifest(repository_root / "manifests/eeg_editbench.jsonl")
    query_ids = sorted({record.concept_id for record in manifest})
    source_by_concept = {
        record.concept_id: record.source_image_path for record in manifest
    }
    image_ids = [source_by_concept[concept_id] for concept_id in query_ids]
    image_ids.extend(record.edited_image_path for record in manifest)
    image_ids = list(dict.fromkeys(image_ids))

    query_index = {value: index for index, value in enumerate(query_ids)}
    image_index = {value: index for index, value in enumerate(image_ids)}
    scores = np.zeros((len(query_ids), len(image_ids)), dtype=np.float64)
    for concept_id in query_ids:
        scores[query_index[concept_id], image_index[source_by_concept[concept_id]]] = (
            2.0
        )
    for record in manifest:
        scores[
            query_index[record.concept_id], image_index[record.edited_image_path]
        ] = 1.0

    result = evaluate_score_matrix(manifest, query_ids, image_ids, scores)

    assert result["counts"] == {
        "concepts": 200,
        "edits": 2137,
        "edits_by_family": {
            "identity": 780,
            "attribute": 979,
            "background": 199,
            "removal": 179,
        },
    }
    assert result["metrics"]["200way_original"]["accuracy"] == 1.0
    assert result["metrics"]["ep_top1"]["accuracy"] == 1.0
    assert result["metrics"]["2afc"]["overall"]["accuracy"] == 1.0
