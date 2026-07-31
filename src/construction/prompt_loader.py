"""Load editable Markdown prompts from the repository-level prompts directory."""

from __future__ import annotations

import sys
from pathlib import Path
from string import Template
from typing import Any


REPOSITORY_PROMPTS_ROOT = Path(__file__).resolve().parents[2] / "prompts"
INSTALLED_PROMPTS_ROOT = Path(sys.prefix) / "share" / "eeg-editbench" / "prompts"
DEFAULT_PROMPTS_ROOT = (
    REPOSITORY_PROMPTS_ROOT
    if REPOSITORY_PROMPTS_ROOT.is_dir()
    else INSTALLED_PROMPTS_ROOT
)


def load_prompt(name: str, *, prompts_root: Path | None = None) -> str:
    root = (prompts_root or DEFAULT_PROMPTS_ROOT).resolve()
    path = (root / name).resolve()
    try:
        path.relative_to(root)
    except ValueError as error:
        raise ValueError(f"prompt path leaves prompts directory: {name}") from error
    if not path.is_file():
        raise FileNotFoundError(f"prompt file does not exist: {path}")
    return path.read_text(encoding="utf-8").rstrip("\n")


def render_prompt(
    name: str,
    *,
    prompts_root: Path | None = None,
    **values: Any,
) -> str:
    template = Template(load_prompt(name, prompts_root=prompts_root))
    try:
        return template.substitute({key: str(value) for key, value in values.items()})
    except KeyError as error:
        raise ValueError(
            f"missing value {error.args[0]!r} for prompt {name}"
        ) from error
