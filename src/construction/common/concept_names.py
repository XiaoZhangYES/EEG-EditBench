"""Shared normalization for human-readable THINGS concept labels."""

from __future__ import annotations

import re


def readable_things_concept_name(raw_concept: str) -> str:
    """Convert a raw THINGS label into the form used by replacement targets."""
    if not isinstance(raw_concept, str) or not raw_concept.strip():
        raise ValueError("raw_concept must be a non-empty string")
    cleaned = raw_concept.strip().replace("_", " ")
    cleaned = re.sub(r"\d+$", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        raise ValueError("cleaned concept is empty")
    return cleaned
