from __future__ import annotations

import csv
import json
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


RAW_DATASET_DIRNAME = "raw_dataset"
HUMAN_ONLY_SPLIT = "dataset"
HUMAN_OR_VLM_PASS_SPLIT = "dataset_human_or_vlm_pass"

MANIFEST_FIELDS = (
    "record_id",
    "concept_id",
    "raw_concept",
    "edit_type",
    "target_key",
    "source_image_path",
    "edited_image_path",
    "filtered_source_image_path",
    "filtered_edited_image_path",
    "vlm_overall_decision",
    "vlm_failure_labels",
    "human_decision",
    "filter_decision",
    "filter_reason",
)

OPTIONAL_MANIFEST_FIELDS = (
    "edit_prompt",
    "vlm_edit_fulfillment",
    "vlm_visual_quality",
    "vlm_semantic_consistency",
    "vlm_rationale",
    "human_review_id",
    "human_sample_reason",
    "human_notes",
)

README_FILENAME = "README.md"
INCLUDED_RECORDS_FILENAME = "included_records.csv"
EXCLUDED_RECORDS_FILENAME = "excluded_records.csv"
SUMMARY_FILENAME = "quality_filter_summary.json"


class FilteredDatasetSplitError(Exception):
    """Raised when filtered split construction cannot continue safely."""


@dataclass(frozen=True)
class SplitConfig:
    name: str
    title: str
    intended_use: str
    rule_summary: str
    primary_recommended: bool = False


@dataclass(frozen=True)
class SplitDecision:
    include: bool
    reason: str


@dataclass(frozen=True)
class SplitBuildResult:
    split_name: str
    output_dir: Path
    included_count: int
    excluded_count: int
    source_image_count: int
    edited_image_count: int
    summary: dict[str, Any]


SPLIT_CONFIGS: dict[str, SplitConfig] = {
    HUMAN_ONLY_SPLIT: SplitConfig(
        name=HUMAN_ONLY_SPLIT,
        title="Human-only filtered object-edit dataset",
        intended_use=(
            "Primary recommended split. It removes only records with an "
            "explicit human fail label and keeps all other generated edits."
        ),
        rule_summary=(
            "If a record has human_decision == fail, exclude it. Otherwise "
            "include it. Human labels override VLM labels."
        ),
        primary_recommended=True,
    ),
    HUMAN_OR_VLM_PASS_SPLIT: SplitConfig(
        name=HUMAN_OR_VLM_PASS_SPLIT,
        title="Human-or-VLM-pass filtered object-edit dataset",
        intended_use=(
            "Combined human/VLM split. Human labels decide reviewed records; "
            "unreviewed records are kept only when VLM passed them."
        ),
        rule_summary=(
            "If a human label exists, include human pass and exclude human fail. "
            "If no human label exists, include only VLM overall_decision == pass."
        ),
    ),
}


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FilteredDatasetSplitError(f"missing CSV input: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _require_text(row: Mapping[str, str], field: str, *, context: str) -> str:
    value = row.get(field, "")
    if not isinstance(value, str) or not value.strip():
        raise FilteredDatasetSplitError(f"{context} missing required field: {field}")
    return value.strip()


def _normalize_decision(
    value: str, *, field: str, context: str, allow_blank: bool = False
) -> str:
    decision = (value or "").strip().lower()
    if allow_blank and not decision:
        return ""
    if decision not in {"pass", "fail", "uncertain"}:
        raise FilteredDatasetSplitError(f"{context} has unsupported {field}: {value!r}")
    return decision


def _index_by_record_id(
    rows: Sequence[dict[str, str]], *, name: str
) -> dict[str, dict[str, str]]:
    indexed: dict[str, dict[str, str]] = {}
    for row in rows:
        record_id = _require_text(row, "record_id", context=name)
        if record_id in indexed:
            raise FilteredDatasetSplitError(
                f"duplicate record_id in {name}: {record_id}"
            )
        indexed[record_id] = row
    return indexed


def _concept_dir_name(row: Mapping[str, str]) -> str:
    concept_id = _require_text(row, "concept_id", context="VLM record")
    raw_concept = _require_text(row, "raw_concept", context=f"VLM record {concept_id}")
    return f"{concept_id}_{raw_concept}"


def _raw_source_path(raw_dataset_dir: Path, row: Mapping[str, str]) -> Path:
    source_name = Path(
        _require_text(row, "source_image_path", context="VLM record")
    ).name
    return raw_dataset_dir / _concept_dir_name(row) / source_name


def _raw_edited_path(raw_dataset_dir: Path, row: Mapping[str, str]) -> Path:
    edited_path = Path(_require_text(row, "edited_image_path", context="VLM record"))
    if edited_path.is_absolute():
        try:
            return edited_path.resolve().relative_to(raw_dataset_dir.resolve())
        except ValueError as exc:
            raise FilteredDatasetSplitError(
                f"edited_image_path is not inside raw dataset: {edited_path}"
            ) from exc
    return edited_path


def _filtered_source_path(
    output_dir: Path, raw_dataset_dir: Path, row: Mapping[str, str]
) -> Path:
    source_path = _raw_source_path(raw_dataset_dir, row)
    try:
        relative = source_path.resolve().relative_to(raw_dataset_dir.resolve())
    except ValueError as exc:
        raise FilteredDatasetSplitError(
            f"derived source path is not inside raw dataset: {source_path}"
        ) from exc
    return output_dir / relative


def _filtered_edited_path(
    output_dir: Path, raw_dataset_dir: Path, row: Mapping[str, str]
) -> Path:
    return output_dir / _raw_edited_path(raw_dataset_dir, row)


def _csv_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return ";".join(str(item) for item in value)
    return str(value)


def _copy_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def read_quality_inputs(
    quality_dir: Path,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    return (
        _read_csv(quality_dir / "vlm_results.csv"),
        _read_csv(quality_dir / "human_review_results.csv"),
        _read_csv(quality_dir / "human_review_failures.csv"),
    )


def validate_quality_inputs(
    vlm_rows: Sequence[dict[str, str]],
    human_rows: Sequence[dict[str, str]],
    human_failure_rows: Sequence[dict[str, str]],
) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]], set[str]]:
    vlm_by_id = _index_by_record_id(vlm_rows, name="vlm_results.csv")
    human_by_id = _index_by_record_id(human_rows, name="human_review_results.csv")
    failure_by_id = _index_by_record_id(
        human_failure_rows, name="human_review_failures.csv"
    )

    for record_id in human_by_id:
        if record_id not in vlm_by_id:
            raise FilteredDatasetSplitError(
                f"human review record has no matching VLM record: {record_id}"
            )

    human_fail_ids = set()
    for record_id, row in human_by_id.items():
        decision = _normalize_decision(
            row.get("human_decision", ""),
            field="human_decision",
            context=f"human review {record_id}",
        )
        if decision == "fail":
            human_fail_ids.add(record_id)

    failure_ids = set(failure_by_id)
    if failure_ids != human_fail_ids:
        missing = sorted(human_fail_ids - failure_ids)[:10]
        extra = sorted(failure_ids - human_fail_ids)[:10]
        raise FilteredDatasetSplitError(
            "human_review_failures.csv does not exactly match human fail rows; "
            f"missing={missing} extra={extra}"
        )

    for record_id, row in vlm_by_id.items():
        _normalize_decision(
            row.get("overall_decision", ""),
            field="overall_decision",
            context=f"VLM record {record_id}",
        )

    return vlm_by_id, human_by_id, failure_ids


def decide_split(
    row: Mapping[str, str], human_row: Mapping[str, str] | None, split_name: str
) -> SplitDecision:
    if split_name not in SPLIT_CONFIGS:
        raise FilteredDatasetSplitError(f"unsupported split: {split_name}")

    record_id = _require_text(row, "record_id", context="VLM record")
    human_decision = ""
    if human_row is not None:
        human_decision = _normalize_decision(
            human_row.get("human_decision", ""),
            field="human_decision",
            context=f"human review {record_id}",
        )

    vlm_decision = _normalize_decision(
        row.get("overall_decision", ""),
        field="overall_decision",
        context=f"VLM record {record_id}",
    )

    if split_name == HUMAN_ONLY_SPLIT:
        if human_decision == "fail":
            return SplitDecision(include=False, reason="human_fail")
        if human_decision == "pass":
            return SplitDecision(include=True, reason="human_pass")
        return SplitDecision(include=True, reason="not_human_failed")

    if human_decision == "fail":
        return SplitDecision(include=False, reason="human_fail")
    if human_decision == "pass":
        return SplitDecision(include=True, reason="human_pass")
    if vlm_decision == "pass":
        return SplitDecision(include=True, reason="unreviewed_vlm_pass")
    return SplitDecision(include=False, reason=f"unreviewed_vlm_{vlm_decision}")


def build_manifest_row(
    row: Mapping[str, str],
    human_row: Mapping[str, str] | None,
    *,
    raw_dataset_dir: Path,
    output_dir: Path,
    decision: SplitDecision,
) -> dict[str, str]:
    record_id = _require_text(row, "record_id", context="VLM record")
    human_decision = ""
    if human_row is not None:
        human_decision = _normalize_decision(
            human_row.get("human_decision", ""),
            field="human_decision",
            context=f"human review {record_id}",
        )

    result = {
        "record_id": record_id,
        "concept_id": _require_text(
            row, "concept_id", context=f"VLM record {record_id}"
        ),
        "raw_concept": _require_text(
            row, "raw_concept", context=f"VLM record {record_id}"
        ),
        "edit_type": _require_text(row, "edit_type", context=f"VLM record {record_id}"),
        "target_key": _require_text(
            row, "target_key", context=f"VLM record {record_id}"
        ),
        "source_image_path": _require_text(
            row, "source_image_path", context=f"VLM record {record_id}"
        ),
        "edited_image_path": _require_text(
            row, "edited_image_path", context=f"VLM record {record_id}"
        ),
        "filtered_source_image_path": str(
            _filtered_source_path(output_dir, raw_dataset_dir, row).resolve()
        ),
        "filtered_edited_image_path": str(
            _filtered_edited_path(output_dir, raw_dataset_dir, row).resolve()
        ),
        "vlm_overall_decision": _normalize_decision(
            row.get("overall_decision", ""),
            field="overall_decision",
            context=f"VLM record {record_id}",
        ),
        "vlm_failure_labels": _csv_value(row.get("failure_labels", "")),
        "human_decision": human_decision,
        "filter_decision": "include" if decision.include else "exclude",
        "filter_reason": decision.reason,
        "edit_prompt": _csv_value(row.get("edit_prompt", "")),
        "vlm_edit_fulfillment": _csv_value(row.get("edit_fulfillment", "")),
        "vlm_visual_quality": _csv_value(row.get("visual_quality", "")),
        "vlm_semantic_consistency": _csv_value(row.get("semantic_consistency", "")),
        "vlm_rationale": _csv_value(row.get("rationale", "")),
        "human_review_id": _csv_value(
            human_row.get("review_id", "") if human_row else ""
        ),
        "human_sample_reason": _csv_value(
            human_row.get("sample_reason", "") if human_row else ""
        ),
        "human_notes": _csv_value(
            human_row.get("human_notes", "") if human_row else ""
        ),
    }
    return result


def build_split_manifest_rows(
    vlm_rows: Sequence[dict[str, str]],
    human_by_id: Mapping[str, dict[str, str]],
    *,
    raw_dataset_dir: Path,
    output_dir: Path,
    split_name: str,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    included: list[dict[str, str]] = []
    excluded: list[dict[str, str]] = []
    for row in vlm_rows:
        record_id = _require_text(row, "record_id", context="VLM record")
        human_row = human_by_id.get(record_id)
        decision = decide_split(row, human_row, split_name)
        manifest_row = build_manifest_row(
            row,
            human_row,
            raw_dataset_dir=raw_dataset_dir,
            output_dir=output_dir,
            decision=decision,
        )
        if decision.include:
            included.append(manifest_row)
        else:
            excluded.append(manifest_row)
    return included, excluded


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(MANIFEST_FIELDS) + list(OPTIONAL_MANIFEST_FIELDS)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: _csv_value(row.get(field, "")) for field in fields})


def _decision_counts(rows: Sequence[Mapping[str, str]], field: str) -> dict[str, int]:
    return dict(
        sorted(Counter((row.get(field, "") or "").strip() for row in rows).items())
    )


def _source_paths_for_included(rows: Sequence[Mapping[str, str]]) -> set[Path]:
    return {
        Path(
            _require_text(
                row, "filtered_source_image_path", context="included manifest"
            )
        )
        for row in rows
    }


def _edited_paths_for_included(rows: Sequence[Mapping[str, str]]) -> set[Path]:
    return {
        Path(
            _require_text(
                row, "filtered_edited_image_path", context="included manifest"
            )
        )
        for row in rows
    }


def _copy_split_images(
    included_rows: Sequence[Mapping[str, str]],
    *,
    raw_dataset_dir: Path,
    output_dir: Path,
) -> tuple[int, int]:
    copied_sources: set[Path] = set()
    copied_edits: set[Path] = set()
    raw_dataset_dir = raw_dataset_dir.resolve()

    for row in included_rows:
        filtered_source = Path(
            _require_text(
                row, "filtered_source_image_path", context="included manifest"
            )
        )
        filtered_edit = Path(
            _require_text(
                row, "filtered_edited_image_path", context="included manifest"
            )
        )
        raw_source = raw_dataset_dir / filtered_source.resolve().relative_to(
            output_dir.resolve()
        )
        raw_edit = raw_dataset_dir / filtered_edit.resolve().relative_to(
            output_dir.resolve()
        )

        if not raw_source.is_file():
            raise FilteredDatasetSplitError(f"raw source image missing: {raw_source}")
        if not raw_edit.is_file():
            raise FilteredDatasetSplitError(f"raw edited image missing: {raw_edit}")

        if filtered_source not in copied_sources:
            _copy_file(raw_source, filtered_source)
            copied_sources.add(filtered_source)
        if filtered_edit not in copied_edits:
            _copy_file(raw_edit, filtered_edit)
            copied_edits.add(filtered_edit)

    return len(copied_sources), len(copied_edits)


def _quality_summary(
    *,
    split_name: str,
    raw_dataset_dir: Path,
    quality_dir: Path,
    output_dir: Path,
    vlm_rows: Sequence[dict[str, str]],
    human_rows: Sequence[dict[str, str]],
    human_failure_ids: set[str],
    included_rows: Sequence[Mapping[str, str]],
    excluded_rows: Sequence[Mapping[str, str]],
    current_v1_splits_equivalent: bool,
) -> dict[str, Any]:
    included_ids = {row["record_id"] for row in included_rows}
    excluded_ids = {row["record_id"] for row in excluded_rows}
    all_ids = included_ids | excluded_ids
    vlm_non_pass_ids = {
        row["record_id"]
        for row in vlm_rows
        if _normalize_decision(
            row.get("overall_decision", ""),
            field="overall_decision",
            context=f"VLM record {row.get('record_id', '')}",
        )
        != "pass"
    }
    human_ids = {row["record_id"] for row in human_rows}

    copied_source_paths = _source_paths_for_included(included_rows)
    copied_edit_paths = _edited_paths_for_included(included_rows)
    missing_filtered_edits = sorted(
        str(path) for path in copied_edit_paths if not path.is_file()
    )
    excluded_edits_present = sorted(
        row["filtered_edited_image_path"]
        for row in excluded_rows
        if row.get("filtered_edited_image_path")
        and Path(row["filtered_edited_image_path"]).exists()
    )

    return {
        "split_name": split_name,
        "rule": SPLIT_CONFIGS[split_name].rule_summary,
        "primary_recommended_split": split_name == HUMAN_ONLY_SPLIT,
        "copy_strategy": "copy",
        "raw_dataset_dir": str(raw_dataset_dir.resolve()),
        "quality_dir": str(quality_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "input_counts": {
            "vlm_records": len(vlm_rows),
            "human_review_records": len(human_rows),
            "human_failure_records": len(human_failure_ids),
            "vlm_overall_decision_counts": _decision_counts(
                vlm_rows, "overall_decision"
            ),
            "human_decision_counts": _decision_counts(human_rows, "human_decision"),
        },
        "output_counts": {
            "included_records": len(included_rows),
            "excluded_records": len(excluded_rows),
            "source_jpg_files": len(copied_source_paths),
            "edited_png_files": len(copied_edit_paths),
        },
        "filter_reason_counts": dict(
            sorted(
                Counter(
                    row["filter_reason"]
                    for row in list(included_rows) + list(excluded_rows)
                ).items()
            )
        ),
        "verification": {
            "included_plus_excluded_records": len(all_ids),
            "record_id_sets_cover_vlm_results": len(all_ids) == len(vlm_rows),
            "included_excluded_record_id_overlap": sorted(included_ids & excluded_ids),
            "all_human_failures_excluded": human_failure_ids.issubset(excluded_ids),
            "human_failure_records_excluded": len(human_failure_ids & excluded_ids),
            "missing_filtered_edited_images": missing_filtered_edits,
            "excluded_filtered_edited_images_present": excluded_edits_present,
            "vlm_fail_or_uncertain_records": len(vlm_non_pass_ids),
            "vlm_fail_or_uncertain_records_human_reviewed": len(
                vlm_non_pass_ids & human_ids
            ),
            "all_vlm_fail_or_uncertain_human_reviewed": vlm_non_pass_ids.issubset(
                human_ids
            ),
            "current_v1_splits_equivalent": current_v1_splits_equivalent,
        },
        "manifests": {
            "included_records": INCLUDED_RECORDS_FILENAME,
            "excluded_records": EXCLUDED_RECORDS_FILENAME,
            "summary": SUMMARY_FILENAME,
        },
    }


def _write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=False)
        handle.write("\n")


def write_raw_dataset_readme(raw_dataset_dir: Path) -> None:
    text = """# Object-edit Dataset, Unfiltered

This directory is the raw generated object-edit dataset. It is intentionally
unfiltered so the original generation outputs remain available for auditing,
rescreening, and comparison experiments.

Current contents:

- 200 source `.jpg` files copied into the concept directories.
- 2210 edited `.png` files under the concept/edit-type layout.
- Generation logs and run artifacts from the image-generation pipeline.

Quality evidence lives in `../quality_control/`, including VLM results,
human review results, human failure records, and the failure diagnosis report.

Named filtered splits live beside this directory:

- `../dataset/` is the primary recommended dataset for downstream training and analysis.
- `../dataset_human_or_vlm_pass/` keeps reviewed
  human-pass records and unreviewed VLM-pass records.

For the current release, the two filtered split directories contain the same edited
image set because all VLM `fail` and `uncertain` records were covered by human
review. This equivalence is a result of the review coverage strategy, not an
implementation error.

Downstream training or evaluation should use a named filtered split unless an
experiment explicitly needs the raw, unfiltered generated data.
"""
    (raw_dataset_dir / README_FILENAME).write_text(text, encoding="utf-8")


def _split_readme_text(
    config: SplitConfig,
    *,
    summary: Mapping[str, Any],
    equivalent_to_other_split: bool,
) -> str:
    counts = summary["output_counts"]
    input_counts = summary["input_counts"]
    primary_sentence = (
        "This is the primary recommended split for downstream training and analysis."
        if config.primary_recommended
        else "This is the combined human/VLM split for comparison and future review-policy changes."
    )
    equivalence_sentence = (
        "For the current release, this split contains the same edited image set as the other filtered split "
        "because all VLM `fail` and `uncertain` records were human-reviewed."
        if equivalent_to_other_split
        else "For the current release, this split does not contain the same edited image set as the other filtered split."
    )

    return f"""# {config.title}

{primary_sentence}

## Rule

{config.rule_summary}

## Provenance

- Raw dataset: `{summary["raw_dataset_dir"]}`
- Quality results: `{summary["quality_dir"]}`
- Copy strategy: `{summary["copy_strategy"]}`
- VLM records: {input_counts["vlm_records"]}
- Human-reviewed records: {input_counts["human_review_records"]}
- Human-fail records: {input_counts["human_failure_records"]}

## Contents

- Source `.jpg` files: {counts["source_jpg_files"]}
- Retained edited `.png` files: {counts["edited_png_files"]}
- Included records: {counts["included_records"]}
- Excluded records: {counts["excluded_records"]}
- Included manifest: `{INCLUDED_RECORDS_FILENAME}`
- Excluded manifest: `{EXCLUDED_RECORDS_FILENAME}`
- Summary: `{SUMMARY_FILENAME}`

The relative concept/edit-type layout from the raw `object_edit_dataset/` is
preserved. Generation logs, PID files, temporary files, and unrelated artifacts
are not copied into this split.

{equivalence_sentence} This equivalence is a consequence of the current review
coverage strategy, not an implementation error. If future VLM `fail` or
`uncertain` records are not all human-reviewed, the two split rules can produce
different retained record sets.
"""


def build_filtered_split(
    *,
    split_name: str,
    raw_dataset_dir: Path,
    quality_dir: Path,
    output_root: Path,
    vlm_rows: Sequence[dict[str, str]],
    human_rows: Sequence[dict[str, str]],
    human_by_id: Mapping[str, dict[str, str]],
    human_failure_ids: set[str],
    current_v1_splits_equivalent: bool,
) -> SplitBuildResult:
    if split_name not in SPLIT_CONFIGS:
        raise FilteredDatasetSplitError(f"unsupported split: {split_name}")
    if not raw_dataset_dir.is_dir():
        raise FilteredDatasetSplitError(
            f"raw dataset directory missing: {raw_dataset_dir}"
        )

    output_dir = output_root / split_name
    if output_dir.exists():
        raise FilteredDatasetSplitError(
            f"refusing to overwrite existing filtered split directory: {output_dir}"
        )
    output_dir.mkdir(parents=True)

    included_rows, excluded_rows = build_split_manifest_rows(
        vlm_rows,
        human_by_id,
        raw_dataset_dir=raw_dataset_dir,
        output_dir=output_dir,
        split_name=split_name,
    )
    _copy_split_images(
        included_rows, raw_dataset_dir=raw_dataset_dir, output_dir=output_dir
    )

    _write_csv(output_dir / INCLUDED_RECORDS_FILENAME, included_rows)
    _write_csv(output_dir / EXCLUDED_RECORDS_FILENAME, excluded_rows)

    summary = _quality_summary(
        split_name=split_name,
        raw_dataset_dir=raw_dataset_dir,
        quality_dir=quality_dir,
        output_dir=output_dir,
        vlm_rows=vlm_rows,
        human_rows=human_rows,
        human_failure_ids=human_failure_ids,
        included_rows=included_rows,
        excluded_rows=excluded_rows,
        current_v1_splits_equivalent=current_v1_splits_equivalent,
    )
    _write_json(output_dir / SUMMARY_FILENAME, summary)
    (output_dir / README_FILENAME).write_text(
        _split_readme_text(
            SPLIT_CONFIGS[split_name],
            summary=summary,
            equivalent_to_other_split=current_v1_splits_equivalent,
        ),
        encoding="utf-8",
    )

    return SplitBuildResult(
        split_name=split_name,
        output_dir=output_dir,
        included_count=summary["output_counts"]["included_records"],
        excluded_count=summary["output_counts"]["excluded_records"],
        source_image_count=summary["output_counts"]["source_jpg_files"],
        edited_image_count=summary["output_counts"]["edited_png_files"],
        summary=summary,
    )


def build_all_filtered_splits(
    *,
    raw_dataset_dir: Path,
    quality_dir: Path,
    output_root: Path,
) -> list[SplitBuildResult]:
    vlm_rows, human_rows, human_failure_rows = read_quality_inputs(quality_dir)
    _vlm_by_id, human_by_id, human_failure_ids = validate_quality_inputs(
        vlm_rows,
        human_rows,
        human_failure_rows,
    )

    existing_split_dirs = [
        output_root / split_name
        for split_name in SPLIT_CONFIGS
        if (output_root / split_name).exists()
    ]
    if existing_split_dirs:
        joined = ", ".join(str(path) for path in existing_split_dirs)
        raise FilteredDatasetSplitError(
            f"refusing to overwrite existing filtered split directories: {joined}"
        )

    included_sets: dict[str, set[str]] = {}
    for split_name in SPLIT_CONFIGS:
        output_dir = output_root / split_name
        included_rows, excluded_rows = build_split_manifest_rows(
            vlm_rows,
            human_by_id,
            raw_dataset_dir=raw_dataset_dir,
            output_dir=output_dir,
            split_name=split_name,
        )
        included_sets[split_name] = {row["record_id"] for row in included_rows}

    current_v1_splits_equivalent = (
        included_sets[HUMAN_ONLY_SPLIT] == included_sets[HUMAN_OR_VLM_PASS_SPLIT]
    )

    write_raw_dataset_readme(raw_dataset_dir)
    results = []
    for split_name in SPLIT_CONFIGS:
        results.append(
            build_filtered_split(
                split_name=split_name,
                raw_dataset_dir=raw_dataset_dir,
                quality_dir=quality_dir,
                output_root=output_root,
                vlm_rows=vlm_rows,
                human_rows=human_rows,
                human_by_id=human_by_id,
                human_failure_ids=human_failure_ids,
                current_v1_splits_equivalent=current_v1_splits_equivalent,
            )
        )
    return results
