"""Single entry point for every dataset-construction stage."""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence


def _commands() -> dict[str, Callable[[list[str] | None], int]]:
    from . import image_editing, result_manifest, source_manifest
    from .quality_control import filter_cli
    from .runners import (
        attribute_generation,
        attribute_prompt_generation,
        background_generation,
        background_prompt_generation,
        edit_quality_check,
        removal_generation,
        removal_prompt_generation,
        replacement_generation,
        replacement_prompt_generation,
        source_understanding,
    )

    return {
        "source-manifest": source_manifest.main,
        "source-understanding": source_understanding.main,
        "attribute-targets": attribute_generation.main,
        "background-targets": background_generation.main,
        "replacement-targets": replacement_generation.main,
        "removal-targets": removal_generation.main,
        "attribute-prompts": attribute_prompt_generation.main,
        "background-prompts": background_prompt_generation.main,
        "replacement-prompts": replacement_prompt_generation.main,
        "removal-prompts": removal_prompt_generation.main,
        "images": image_editing.main,
        "result-manifest": result_manifest.main,
        "quality-control": edit_quality_check.main,
        "filter": filter_cli.main,
    }


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    commands = _commands()
    if not arguments or arguments[0] in {"-h", "--help"}:
        print("usage: eeg-editbench-build STAGE [stage options]")
        print("stages:")
        for name in commands:
            print(f"  {name}")
        return 0
    stage = arguments.pop(0)
    try:
        command = commands[stage]
    except KeyError as error:
        raise SystemExit(f"unknown construction stage: {stage}") from error
    return command(arguments)


if __name__ == "__main__":
    raise SystemExit(main())
