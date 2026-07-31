from pathlib import Path

import pytest

from construction.prompt_loader import load_prompt, render_prompt


def test_render_prompt_uses_editable_prompt_directory(tmp_path: Path) -> None:
    (tmp_path / "custom.md").write_text("Target: ${target}\n", encoding="utf-8")
    assert (
        render_prompt("custom.md", prompts_root=tmp_path, target="blue")
        == "Target: blue"
    )


def test_prompt_loader_rejects_paths_outside_prompt_directory(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="leaves prompts directory"):
        load_prompt("../outside.md", prompts_root=tmp_path)
