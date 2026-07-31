"""Copy this file and connect the three methods to your own model."""

from __future__ import annotations

from pathlib import Path

import numpy as np


class Adapter:
    def __init__(self, config: dict) -> None:
        # Load the user's checkpoint and model settings here.
        self.config = config

    def encode_eeg(self, eeg_data: Path, query_ids: list[str]) -> np.ndarray:
        """Return one EEG embedding per query ID, in the given order."""
        raise NotImplementedError

    def encode_images(self, image_paths: list[Path]) -> np.ndarray:
        """Return one image embedding per path, in the given order."""
        raise NotImplementedError

    def score_matrix(
        self,
        query_embeddings: np.ndarray,
        image_embeddings: np.ndarray,
    ) -> np.ndarray:
        """Return shape [number of EEG queries, number of images]."""
        raise NotImplementedError


def create_adapter(config: dict) -> Adapter:
    return Adapter(config)
