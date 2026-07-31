"""Compute the official single-run EEG-EditBench metrics."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np

from .manifest import ManifestRecord


FAMILY_ORDER = ("identity", "attribute", "background", "removal")


def _family(edit_type: str) -> str:
    return "identity" if edit_type == "replacement" else edit_type


def _accuracy(correct: int, total: int) -> dict[str, float | int | None]:
    return {
        "accuracy": correct / total if total else None,
        "correct": correct,
        "total": total,
    }


def evaluate_score_matrix(
    manifest: Sequence[ManifestRecord],
    query_ids: Sequence[str],
    image_ids: Sequence[str],
    scores: np.ndarray,
) -> dict[str, Any]:
    score_matrix = np.asarray(scores, dtype=np.float64)
    if score_matrix.shape != (len(query_ids), len(image_ids)):
        raise ValueError("score matrix shape does not match query_ids and image_ids")
    if not np.all(np.isfinite(score_matrix)):
        raise ValueError("score matrix contains non-finite values")
    if len(set(query_ids)) != len(query_ids):
        raise ValueError("query_ids contains duplicates")
    if len(set(image_ids)) != len(image_ids):
        raise ValueError("image_ids contains duplicates")

    query_index = {value: index for index, value in enumerate(query_ids)}
    image_index = {value: index for index, value in enumerate(image_ids)}
    records_by_concept: dict[str, list[ManifestRecord]] = defaultdict(list)
    source_by_concept: dict[str, str] = {}
    for record in manifest:
        records_by_concept[record.concept_id].append(record)
        previous_source = source_by_concept.setdefault(
            record.concept_id, record.source_image_path
        )
        if previous_source != record.source_image_path:
            raise ValueError(
                f"concept {record.concept_id} has more than one source image"
            )

    concept_ids = sorted(records_by_concept)
    missing_queries = [value for value in concept_ids if value not in query_index]
    required_images = set(source_by_concept.values()) | {
        record.edited_image_path for record in manifest
    }
    missing_images = sorted(required_images - set(image_index))
    if missing_queries:
        raise ValueError(f"scores are missing query IDs: {missing_queries[:3]}")
    if missing_images:
        raise ValueError(f"scores are missing image IDs: {missing_images[:3]}")

    original_paths = [source_by_concept[concept_id] for concept_id in concept_ids]
    original_columns = [image_index[path] for path in original_paths]
    retrieval_correct = 0
    ep_correct = 0
    family_correct = {family: 0 for family in FAMILY_ORDER}
    family_total = {family: 0 for family in FAMILY_ORDER}

    for concept_id in concept_ids:
        query_row = query_index[concept_id]
        source_column = image_index[source_by_concept[concept_id]]
        source_score = float(score_matrix[query_row, source_column])

        other_original_scores = [
            float(score_matrix[query_row, column])
            for column in original_columns
            if column != source_column
        ]
        if all(source_score > value for value in other_original_scores):
            retrieval_correct += 1

        edit_scores: list[float] = []
        for record in records_by_concept[concept_id]:
            edit_score = float(
                score_matrix[query_row, image_index[record.edited_image_path]]
            )
            edit_scores.append(edit_score)
            family = _family(record.edit_type)
            family_total[family] += 1
            if source_score > edit_score:
                family_correct[family] += 1
        if all(source_score > value for value in edit_scores):
            ep_correct += 1

    overall_correct = sum(family_correct.values())
    overall_total = sum(family_total.values())
    by_family = {
        family: _accuracy(family_correct[family], family_total[family])
        for family in FAMILY_ORDER
    }
    by_family["overall"] = _accuracy(overall_correct, overall_total)

    return {
        "counts": {
            "concepts": len(concept_ids),
            "edits": len(manifest),
            "edits_by_family": {
                family: family_total[family] for family in FAMILY_ORDER
            },
        },
        "metrics": {
            "200way_original": _accuracy(retrieval_correct, len(concept_ids)),
            "ep_top1": _accuracy(ep_correct, len(concept_ids)),
            "2afc": by_family,
        },
    }
