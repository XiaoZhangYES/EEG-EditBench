from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from evaluation.runner import main


def _write_manifest(path: Path) -> None:
    records = [
        {
            "record_id": "a1",
            "concept_id": "00001",
            "edit_type": "attribute",
            "source_image_path": "data/images/c1/source.jpg",
            "edited_image_path": "data/images/c1/edit.png",
        }
    ]
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )


def test_scores_command_writes_one_results_file(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.jsonl"
    _write_manifest(manifest)
    scores = tmp_path / "scores.npz"
    np.savez(
        scores,
        query_ids=np.asarray(["00001"]),
        image_ids=np.asarray(["data/images/c1/source.jpg", "data/images/c1/edit.png"]),
        scores=np.asarray([[0.9, 0.4]]),
    )
    output = tmp_path / "results.json"

    assert (
        main(
            [
                "scores",
                "--manifest",
                str(manifest),
                "--input",
                str(scores),
                "--output",
                str(output),
            ]
        )
        == 0
    )

    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["input_type"] == "scores"
    assert result["metrics"]["ep_top1"]["accuracy"] == 1.0
    assert sorted(
        path.name for path in tmp_path.iterdir() if path.name.startswith("results")
    ) == ["results.json"]
