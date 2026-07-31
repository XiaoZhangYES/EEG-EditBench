from __future__ import annotations

from pathlib import Path

import numpy as np

from adapters.loader import build_model_scores, load_adapter
from evaluation.manifest import ManifestRecord


def test_model_adapter_builds_standard_score_payload(tmp_path: Path) -> None:
    adapter_file = tmp_path / "user_adapter.py"
    adapter_file.write_text(
        """
import numpy as np

class Adapter:
    def encode_eeg(self, eeg_data, query_ids):
        return np.asarray([[1.0, 0.0] for _ in query_ids])

    def encode_images(self, image_paths):
        return np.asarray([
            [1.0, 0.0] if path.name == "source.jpg" else [0.0, 1.0]
            for path in image_paths
        ])

    def score_matrix(self, query_embeddings, image_embeddings):
        return query_embeddings @ image_embeddings.T

def create_adapter(config):
    return Adapter()
""",
        encoding="utf-8",
    )
    repository_root = tmp_path / "repository"
    source = repository_root / "data/images/c1/source.jpg"
    edited = repository_root / "data/images/c1/edit.png"
    edited.parent.mkdir(parents=True)
    source.write_bytes(b"source")
    edited.write_bytes(b"edited")
    eeg_data = tmp_path / "eeg.npy"
    np.save(eeg_data, np.zeros((1, 1)))
    manifest = [
        ManifestRecord(
            "a1",
            "00001",
            "attribute",
            "data/images/c1/source.jpg",
            "data/images/c1/edit.png",
        )
    ]

    adapter = load_adapter(adapter_file, config={})
    payload = build_model_scores(
        adapter,
        manifest,
        repository_root=repository_root,
        eeg_data=eeg_data,
    )

    assert payload.query_ids == ("00001",)
    assert payload.image_ids == (
        "data/images/c1/source.jpg",
        "data/images/c1/edit.png",
    )
    np.testing.assert_array_equal(payload.scores, [[1.0, 0.0]])
