from __future__ import annotations

from ..prompt_loader import render_prompt

import csv
import json
import math
import random
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Dict, List, Sequence

from ..common import pipeline_common
from ..common.pipeline_common import (
    BatchSummary,
    PipelineError,
    PipelineParseError,
    PipelineValidationError,
    RuntimeConfig,
    build_raw_audit_record_base,
    parse_model_json as _parse_model_json_common,
    run_batch,
)


CANONICAL_FILENAME = "vlm_results.jsonl"
RAW_FILENAME = "vlm_results_raw.jsonl"
CSV_FILENAME = "vlm_results.csv"
HUMAN_REVIEW_MANIFEST_FILENAME = "human_review_manifest.csv"
HUMAN_ANNOTATION_TEMPLATE_FILENAME = "human_annotation_template.csv"
HUMAN_REVIEW_DIRNAME = "human_review"
HUMAN_REVIEW_INDEX_FILENAME = "index.html"

STATUS_VALUES = {"pass", "fail", "uncertain"}
FAILURE_LABELS = {
    "edit_error",
    "visual_artifact",
    "semantic_drift",
    "comparison_needed",
    "prompt_ambiguous",
    "missing_image",
    "other",
}

ATTRIBUTE_TYPE_LABELS_ZH = {
    "color": "颜色",
    "material_or_finish": "材质或表面质感",
    "texture_or_pattern": "纹理或图案",
    "shape_or_size": "形状或大小",
    "state_or_condition": "状态或磨损程度",
}

MANIFEST_REQUIRED_KEYS = (
    "record_id",
    "concept_id",
    "raw_concept",
    "edit_type",
    "target_key",
    "source_image_path",
    "edited_image_path",
    "edit_prompt",
)

RESULT_FIELDS = (
    "record_id",
    "concept_id",
    "raw_concept",
    "edit_type",
    "target_key",
    "source_image_path",
    "edited_image_path",
    "edit_prompt",
    "edit_fulfillment",
    "visual_quality",
    "semantic_consistency",
    "overall_decision",
    "failure_labels",
    "rationale",
)

HUMAN_REVIEW_FIELDS = (
    "review_id",
    "sample_reason",
    "record_id",
    "concept_id",
    "raw_concept",
    "edit_type",
    "target_key",
    "source_image_path",
    "edited_image_path",
    "edit_prompt",
    "vlm_edit_fulfillment",
    "vlm_visual_quality",
    "vlm_semantic_consistency",
    "vlm_overall_decision",
    "vlm_failure_labels",
    "vlm_rationale",
)

HUMAN_TEMPLATE_EXTRA_FIELDS = (
    "human_edit_fulfillment",
    "human_visual_quality",
    "human_semantic_consistency",
    "human_failure_labels",
    "human_notes",
)


class EditQualityCheckError(PipelineError):
    """Base exception for edit-quality checking failures."""


class EditQualityCheckParseError(EditQualityCheckError, PipelineParseError):
    """Raised when a VLM response cannot be parsed as one JSON object."""


class EditQualityCheckValidationError(EditQualityCheckError, PipelineValidationError):
    """Raised when a VLM quality record violates the expected schema."""


def parse_model_json(text: str) -> Dict[str, Any]:
    return _parse_model_json_common(text, parse_error_class=EditQualityCheckParseError)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return pipeline_common.read_jsonl(path, error_class=EditQualityCheckError)


def _required_string(record: Mapping[str, Any], key: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise EditQualityCheckError(f"{key} must be a non-empty string")
    return value.strip()


def _required_validation_string(record: Mapping[str, Any], key: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise EditQualityCheckValidationError(f"{key} must be a non-empty string")
    return value.strip()


def read_manifest(path: Path) -> List[Dict[str, Any]]:
    records = read_jsonl(path)
    seen: set[str] = set()
    for record in records:
        for key in MANIFEST_REQUIRED_KEYS:
            _required_string(record, key)
        record_id = _required_string(record, "record_id")
        if record_id in seen:
            raise EditQualityCheckError(f"duplicate record_id in manifest: {record_id}")
        seen.add(record_id)
    return records


def read_successful_record_ids(canonical_path: Path) -> set[str]:
    return {
        _required_string(record, "record_id") for record in read_jsonl(canonical_path)
    }


def prepare_quality_jobs(
    manifest_records: Sequence[Dict[str, Any]],
    canonical_path: Path,
    *,
    force: bool,
    limit: int | None,
) -> tuple[List[Dict[str, Any]], int]:
    if limit is not None and limit < 0:
        raise EditQualityCheckError("limit must be non-negative")

    successful_ids = set() if force else read_successful_record_ids(canonical_path)
    pending: List[Dict[str, Any]] = []
    skipped = 0
    for record in manifest_records:
        record_id = _required_string(record, "record_id")
        if record_id in successful_ids:
            skipped += 1
            continue
        pending.append(dict(record))

    if limit is not None:
        pending = pending[:limit]
    return pending, skipped


def find_manifest_record(
    records: Sequence[Mapping[str, Any]], record_id: str
) -> Mapping[str, Any]:
    matches = [record for record in records if record.get("record_id") == record_id]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise EditQualityCheckError(f"duplicate record_id: {record_id}")
    raise EditQualityCheckError(f"record_id not found: {record_id}")


def build_quality_prompt(record: Mapping[str, Any]) -> str:
    return render_prompt(
        "quality_control.md",
        edit_type=_required_string(record, "edit_type"),
        raw_concept=_required_string(record, "raw_concept"),
        target_key=_required_string(record, "target_key"),
        edit_prompt=_required_string(record, "edit_prompt"),
    )


def _normalize_status(value: Any, key: str) -> str:
    if not isinstance(value, str):
        raise EditQualityCheckValidationError(f"{key} must be a string")
    status = value.strip().lower().replace(" ", "_").replace("-", "_")
    if status not in STATUS_VALUES:
        raise EditQualityCheckValidationError(
            f"{key} must be one of {sorted(STATUS_VALUES)}"
        )
    return status


def _normalize_failure_labels(value: Any) -> List[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise EditQualityCheckValidationError("failure_labels must be a list")
    labels: List[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise EditQualityCheckValidationError(
                "failure_labels items must be non-empty strings"
            )
        label = item.strip().lower().replace(" ", "_").replace("-", "_")
        if label not in FAILURE_LABELS:
            raise EditQualityCheckValidationError(
                f"unsupported failure label: {item}; allowed labels are {sorted(FAILURE_LABELS)}"
            )
        if label not in labels:
            labels.append(label)
    return labels


def _overall_from_dimensions(
    edit_fulfillment: str,
    visual_quality: str,
    semantic_consistency: str,
) -> str:
    statuses = [edit_fulfillment, visual_quality, semantic_consistency]
    if "fail" in statuses:
        return "fail"
    if "uncertain" in statuses:
        return "uncertain"
    return "pass"


def _default_failure_labels(
    *,
    edit_fulfillment: str,
    visual_quality: str,
    semantic_consistency: str,
    labels: Sequence[str],
) -> List[str]:
    result = list(labels)
    if edit_fulfillment == "fail" and "edit_error" not in result:
        result.append("edit_error")
    if visual_quality == "fail" and "visual_artifact" not in result:
        result.append("visual_artifact")
    if semantic_consistency == "fail" and "semantic_drift" not in result:
        result.append("semantic_drift")
    if (
        "uncertain" in {edit_fulfillment, visual_quality, semantic_consistency}
        and not result
    ):
        result.append("comparison_needed")
    return result


def validate_quality_record(
    parsed: Mapping[str, Any],
    source_record: Mapping[str, Any],
) -> Dict[str, Any]:
    edit_fulfillment = _normalize_status(
        parsed.get("edit_fulfillment"), "edit_fulfillment"
    )
    visual_quality = _normalize_status(parsed.get("visual_quality"), "visual_quality")
    semantic_consistency = _normalize_status(
        parsed.get("semantic_consistency"), "semantic_consistency"
    )
    overall_decision = _overall_from_dimensions(
        edit_fulfillment,
        visual_quality,
        semantic_consistency,
    )
    labels = _normalize_failure_labels(parsed.get("failure_labels", []))
    labels = _default_failure_labels(
        edit_fulfillment=edit_fulfillment,
        visual_quality=visual_quality,
        semantic_consistency=semantic_consistency,
        labels=labels,
    )
    rationale = _required_validation_string(parsed, "rationale")

    result = {
        key: _required_string(source_record, key) for key in MANIFEST_REQUIRED_KEYS
    }
    result.update(
        {
            "edit_fulfillment": edit_fulfillment,
            "visual_quality": visual_quality,
            "semantic_consistency": semantic_consistency,
            "overall_decision": overall_decision,
            "failure_labels": labels,
            "rationale": rationale,
        }
    )
    return result


def build_missing_image_record(
    record: Mapping[str, Any], _canonical_path: Path
) -> tuple[Mapping[str, Any], str] | None:
    edited_image_path = Path(_required_string(record, "edited_image_path"))
    if edited_image_path.exists():
        return None
    result = {key: _required_string(record, key) for key in MANIFEST_REQUIRED_KEYS}
    result.update(
        {
            "edit_fulfillment": "uncertain",
            "visual_quality": "fail",
            "semantic_consistency": "uncertain",
            "overall_decision": "fail",
            "failure_labels": ["missing_image"],
            "rationale": "Edited image file is missing, so the sample cannot be audited by VLM.",
        }
    )
    return result, "missing_image"


def build_raw_audit_record(
    record: Mapping[str, Any],
    *,
    status: str,
    generation_mode: str,
    attempt_count: int,
    raw_model_response: Any,
    parsed_record: Mapping[str, Any] | None,
    errors: List[str],
    runtime: Mapping[str, Any],
) -> Dict[str, Any]:
    return build_raw_audit_record_base(
        record,
        status=status,
        generation_mode=generation_mode,
        attempt_count=attempt_count,
        raw_model_response=raw_model_response,
        parsed_record=parsed_record,
        errors=errors,
        runtime=runtime,
        extra_fields={
            "record_id": record.get("record_id"),
            "edit_type": record.get("edit_type"),
            "target_key": record.get("target_key"),
            "source_image_path": record.get("source_image_path"),
            "edited_image_path": record.get("edited_image_path"),
            "edit_prompt": record.get("edit_prompt"),
        },
    )


def run_edit_quality_check_batch(
    records: List[Dict[str, Any]],
    *,
    infer_one,
    output_dir: Path,
    runtime: RuntimeConfig,
    retries: int,
    overwrite_output: bool = False,
) -> BatchSummary:
    return run_batch(
        records,
        infer_one=infer_one,
        output_dir=output_dir,
        runtime=runtime,
        retries=retries,
        canonical_filename=CANONICAL_FILENAME,
        raw_filename=RAW_FILENAME,
        parse_fn=parse_model_json,
        validate_fn=validate_quality_record,
        audit_fn=build_raw_audit_record,
        error_class=EditQualityCheckError,
        pre_check=build_missing_image_record,
        overwrite_output=overwrite_output,
    )


def _csv_value(value: Any) -> str:
    if isinstance(value, list):
        return ";".join(str(item) for item in value)
    if value is None:
        return ""
    return str(value)


def _parse_target_key(target_key: str) -> Dict[str, str]:
    parsed: Dict[str, str] = {}
    for part in target_key.split("|"):
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        key = key.strip()
        value = value.strip()
        if key:
            parsed[key] = value
    return parsed


def _display_concept(raw_concept: str) -> str:
    return raw_concept.strip().replace("_", " ")


def build_chinese_review_instruction(record: Mapping[str, Any]) -> str:
    edit_type = _required_string(record, "edit_type")
    raw_concept = _display_concept(_required_string(record, "raw_concept"))
    target = _parse_target_key(_required_string(record, "target_key"))

    if edit_type == "attribute":
        attribute_type = target.get("attribute_type", "属性")
        attribute_label = ATTRIBUTE_TYPE_LABELS_ZH.get(attribute_type, attribute_type)
        target_attribute = target.get("target_attribute", "指定目标属性")
        return (
            f"请检查编辑图是否把原图中的 {raw_concept} 的{attribute_label}改成"
            f"「{target_attribute}」，同时图像自然、没有明显生成错误。"
        )

    if edit_type == "replacement":
        target_concept = target.get("target_concept", "目标物体")
        return (
            f"请检查编辑图是否把原图中的 {raw_concept} 替换为「{target_concept}」，"
            "并且替换后的物体位置、尺度和场景关系自然合理。"
        )

    if edit_type == "background":
        target_scene = target.get("target_scene", "目标背景")
        return (
            f"请检查编辑图是否把背景改成「{target_scene}」，同时主体保持合理，"
            "画面自然、没有明显生成错误。"
        )

    if edit_type == "removal":
        return (
            f"请检查编辑图是否移除了原图中的 {raw_concept}，并且没有明显残留、"
            "空洞、伪影或不自然背景。"
        )

    return "请检查编辑图是否满足编辑要求，并且图像自然、没有明显生成错误。"


def write_results_csv(records: Sequence[Mapping[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(RESULT_FIELDS))
        writer.writeheader()
        for record in records:
            writer.writerow(
                {field: _csv_value(record.get(field)) for field in RESULT_FIELDS}
            )


def build_human_review_records(
    vlm_records: Sequence[Mapping[str, Any]],
    *,
    pass_sample_rate: float,
    seed: int,
) -> List[Dict[str, Any]]:
    if pass_sample_rate < 0 or pass_sample_rate > 1:
        raise EditQualityCheckError("pass_sample_rate must be between 0 and 1")

    selected: List[tuple[Mapping[str, Any], str]] = []
    pass_by_type: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in vlm_records:
        decision = _required_string(record, "overall_decision")
        if decision == "fail":
            selected.append((record, "vlm_fail"))
        elif decision == "uncertain":
            selected.append((record, "vlm_uncertain"))
        elif decision == "pass":
            pass_by_type[_required_string(record, "edit_type")].append(record)
        else:
            raise EditQualityCheckError(f"unsupported overall_decision: {decision}")

    rng = random.Random(seed)
    for edit_type in sorted(pass_by_type):
        candidates = list(pass_by_type[edit_type])
        rng.shuffle(candidates)
        sample_size = math.ceil(len(candidates) * pass_sample_rate)
        selected.extend(
            (record, "vlm_pass_random_sample") for record in candidates[:sample_size]
        )

    selected.sort(
        key=lambda item: (
            _required_string(item[0], "edit_type"),
            _required_string(item[0], "record_id"),
        )
    )
    review_records: List[Dict[str, Any]] = []
    for index, (record, sample_reason) in enumerate(selected, start=1):
        review_records.append(
            {
                "review_id": f"review_{index:04d}",
                "sample_reason": sample_reason,
                "record_id": _required_string(record, "record_id"),
                "concept_id": _required_string(record, "concept_id"),
                "raw_concept": _required_string(record, "raw_concept"),
                "edit_type": _required_string(record, "edit_type"),
                "target_key": _required_string(record, "target_key"),
                "source_image_path": _required_string(record, "source_image_path"),
                "edited_image_path": _required_string(record, "edited_image_path"),
                "edit_prompt": _required_string(record, "edit_prompt"),
                "vlm_edit_fulfillment": _required_string(record, "edit_fulfillment"),
                "vlm_visual_quality": _required_string(record, "visual_quality"),
                "vlm_semantic_consistency": _required_string(
                    record, "semantic_consistency"
                ),
                "vlm_overall_decision": _required_string(record, "overall_decision"),
                "vlm_failure_labels": _csv_value(record.get("failure_labels")),
                "vlm_rationale": _required_string(record, "rationale"),
            }
        )
    return review_records


def write_human_review_csv(
    records: Sequence[Mapping[str, Any]], output_path: Path
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(HUMAN_REVIEW_FIELDS))
        writer.writeheader()
        for record in records:
            writer.writerow(
                {field: _csv_value(record.get(field)) for field in HUMAN_REVIEW_FIELDS}
            )


def write_human_annotation_template(
    records: Sequence[Mapping[str, Any]], output_path: Path
) -> None:
    fields = list(HUMAN_REVIEW_FIELDS) + list(HUMAN_TEMPLATE_EXTRA_FIELDS)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            row = {
                field: _csv_value(record.get(field)) for field in HUMAN_REVIEW_FIELDS
            }
            for field in HUMAN_TEMPLATE_EXTRA_FIELDS:
                row[field] = ""
            writer.writerow(row)


def _image_src(path_text: str) -> str:
    path = Path(path_text)
    if path.is_absolute():
        return path.as_posix()
    return path.resolve().as_posix()


def write_human_review_html(
    records: Sequence[Mapping[str, Any]], output_path: Path
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload: List[Dict[str, str]] = []
    for record in records:
        payload.append(
            {
                "review_id": _required_string(record, "review_id"),
                "sample_reason": _required_string(record, "sample_reason"),
                "record_id": _required_string(record, "record_id"),
                "concept_id": _required_string(record, "concept_id"),
                "raw_concept": _required_string(record, "raw_concept"),
                "edit_type": _required_string(record, "edit_type"),
                "target_key": _required_string(record, "target_key"),
                "source_image_path": _image_src(
                    _required_string(record, "source_image_path")
                ),
                "edited_image_path": _image_src(
                    _required_string(record, "edited_image_path")
                ),
                "review_instruction_zh": build_chinese_review_instruction(record),
                "edit_prompt": _required_string(record, "edit_prompt"),
                "vlm_edit_fulfillment": _required_string(
                    record, "vlm_edit_fulfillment"
                ),
                "vlm_visual_quality": _required_string(record, "vlm_visual_quality"),
                "vlm_semantic_consistency": _required_string(
                    record, "vlm_semantic_consistency"
                ),
                "vlm_overall_decision": _required_string(
                    record, "vlm_overall_decision"
                ),
                "vlm_failure_labels": _csv_value(record.get("vlm_failure_labels")),
                "vlm_rationale": _required_string(record, "vlm_rationale"),
            }
        )
    payload_json = (
        json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )

    document = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Edit Quality Human Review</title>
  <style>
    :root {{
      color-scheme: light;
      --bg: #f4f4f1;
      --panel: #fff;
      --text: #202124;
      --muted: #666;
      --border: #d8d8d2;
      --pass: #176b3a;
      --pass-bg: #e8f4ec;
      --fail: #9a2f24;
      --fail-bg: #f8e9e7;
      --focus: #2458a6;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: Arial, sans-serif;
      color: var(--text);
      background: var(--bg);
    }}
    header {{
      position: sticky;
      top: 0;
      z-index: 2;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      padding: 12px 20px;
      border-bottom: 1px solid var(--border);
      background: rgba(255, 255, 255, 0.96);
    }}
    h1 {{
      margin: 0;
      font-size: 18px;
      font-weight: 700;
    }}
    .progress {{
      min-width: 220px;
      font-size: 14px;
      color: var(--muted);
      text-align: right;
    }}
    main {{
      width: min(1280px, calc(100vw - 32px));
      margin: 16px auto 28px;
      display: grid;
      gap: 14px;
    }}
    .prompt {{
      padding: 14px 16px;
      border: 1px solid var(--border);
      border-radius: 6px;
      background: var(--panel);
      font-size: 16px;
      line-height: 1.45;
      white-space: pre-wrap;
    }}
    .images {{
      display: grid;
      grid-template-columns: repeat(2, minmax(280px, 1fr));
      gap: 14px;
      align-items: start;
    }}
    figure {{
      margin: 0;
      padding: 10px;
      border: 1px solid var(--border);
      border-radius: 6px;
      background: var(--panel);
    }}
    img {{
      display: block;
      width: 100%;
      height: min(58vh, 560px);
      object-fit: contain;
      background: #fafafa;
    }}
    figcaption {{
      margin-top: 8px;
      font-size: 13px;
      color: var(--muted);
      text-align: center;
    }}
    .decision-bar {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
    }}
    button {{
      min-height: 44px;
      border: 1px solid var(--border);
      border-radius: 6px;
      background: var(--panel);
      color: var(--text);
      font-size: 15px;
      font-weight: 700;
      cursor: pointer;
    }}
    button:focus-visible {{
      outline: 3px solid var(--focus);
      outline-offset: 2px;
    }}
    .decision {{
      min-height: 56px;
      font-size: 20px;
    }}
    .decision.pass {{
      border-color: #83b896;
      color: var(--pass);
      background: var(--pass-bg);
    }}
    .decision.fail {{
      border-color: #d09a92;
      color: var(--fail);
      background: var(--fail-bg);
    }}
    .decision.active {{
      color: #fff;
    }}
    .decision.pass.active {{ background: var(--pass); border-color: var(--pass); }}
    .decision.fail.active {{ background: var(--fail); border-color: var(--fail); }}
    .nav {{
      display: flex;
      justify-content: space-between;
      gap: 12px;
    }}
    .secondary-actions {{
      display: flex;
      gap: 10px;
      justify-content: flex-end;
      flex-wrap: wrap;
    }}
    details {{
      border: 1px solid var(--border);
      border-radius: 6px;
      background: var(--panel);
      padding: 10px 12px;
    }}
    summary {{
      cursor: pointer;
      color: var(--muted);
      font-size: 14px;
    }}
    .details-grid {{
      display: grid;
      grid-template-columns: 160px 1fr;
      gap: 8px 12px;
      margin-top: 12px;
      font-size: 13px;
      line-height: 1.4;
      overflow-wrap: anywhere;
    }}
    .details-grid .label {{
      color: var(--muted);
      font-weight: 700;
    }}
    textarea {{
      width: 100%;
      min-height: 70px;
      resize: vertical;
      padding: 8px;
      border: 1px solid var(--border);
      border-radius: 6px;
      font-family: Arial, sans-serif;
      font-size: 14px;
    }}
    @media (max-width: 760px) {{
      header {{ align-items: flex-start; flex-direction: column; }}
      .progress {{ min-width: 0; text-align: left; }}
      .images, .decision-bar {{ grid-template-columns: 1fr; }}
      img {{ height: min(48vh, 440px); }}
      .details-grid {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <header>
    <h1>Edit Quality Human Review</h1>
    <div class="progress" id="progress"></div>
  </header>
  <main>
    <section class="prompt" id="prompt"></section>
    <section class="images">
      <figure>
        <img id="sourceImage" alt="Source image">
        <figcaption>Original</figcaption>
      </figure>
      <figure>
        <img id="editedImage" alt="Edited image">
        <figcaption>Edited</figcaption>
      </figure>
    </section>
    <section class="decision-bar" aria-label="Human decision">
      <button class="decision pass" type="button" data-decision="pass">通过</button>
      <button class="decision fail" type="button" data-decision="fail">不通过</button>
    </section>
    <section class="nav">
      <button type="button" id="prevButton">上一张</button>
      <button type="button" id="nextButton">下一张</button>
    </section>
    <details>
      <summary>Details and optional notes</summary>
      <div class="details-grid" id="detailsGrid"></div>
      <label>
        <span class="label">human_notes</span>
        <textarea id="notes" placeholder="Optional notes for exported CSV"></textarea>
      </label>
    </details>
    <section class="secondary-actions">
      <button type="button" id="exportButton">导出 CSV</button>
      <button type="button" id="clearButton">清空本地标注</button>
    </section>
  </main>
  <script>
    const samples = {payload_json};
    const storageKey = "v1_edit_quality_human_review_pass_fail";
    let index = 0;
    let saved = loadSaved();

    function loadSaved() {{
      try {{
        const parsed = JSON.parse(localStorage.getItem(storageKey) || "{{}}");
        return parsed && typeof parsed === "object" ? parsed : {{}};
      }} catch (_error) {{
        return {{}};
      }}
    }}

    function persist() {{
      localStorage.setItem(storageKey, JSON.stringify(saved));
    }}

    function escapeHtml(value) {{
      return String(value ?? "")
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#39;");
    }}

    function currentRecord() {{
      return samples[index];
    }}

    function currentState() {{
      return saved[currentRecord().record_id] || {{}};
    }}

    function reviewedCount() {{
      return samples.filter((sample) => saved[sample.record_id]?.human_decision).length;
    }}

    function render() {{
      if (!samples.length) {{
        document.getElementById("progress").textContent = "0 / 0";
        return;
      }}
      const sample = currentRecord();
      const state = currentState();
      document.getElementById("progress").textContent =
        `${{index + 1}} / ${{samples.length}} · 已标注 ${{reviewedCount()}} · 剩余 ${{samples.length - reviewedCount()}}`;
      document.getElementById("prompt").textContent = sample.review_instruction_zh;
      document.getElementById("sourceImage").src = sample.source_image_path;
      document.getElementById("editedImage").src = sample.edited_image_path;
      document.querySelectorAll(".decision").forEach((button) => {{
        button.classList.toggle("active", button.dataset.decision === state.human_decision);
      }});
      document.getElementById("prevButton").disabled = index === 0;
      document.getElementById("nextButton").disabled = index >= samples.length - 1;
      document.getElementById("notes").value = state.human_notes || "";
      renderDetails(sample);
    }}

    function renderDetails(sample) {{
      const fields = [
        ["review_id", sample.review_id],
        ["sample_reason", sample.sample_reason],
        ["record_id", sample.record_id],
        ["edit_type", sample.edit_type],
        ["target_key", sample.target_key],
        ["original_edit_prompt", sample.edit_prompt],
        ["source_image_path", sample.source_image_path],
        ["edited_image_path", sample.edited_image_path],
        ["vlm_decision", sample.vlm_overall_decision],
        ["vlm_labels", sample.vlm_failure_labels],
        ["vlm_rationale", sample.vlm_rationale],
      ];
      document.getElementById("detailsGrid").innerHTML = fields
        .map(([key, value]) => `<div class="label">${{escapeHtml(key)}}</div><div>${{escapeHtml(value)}}</div>`)
        .join("");
    }}

    function choose(decision) {{
      const sample = currentRecord();
      saved[sample.record_id] = {{
        human_decision: decision,
        human_notes: document.getElementById("notes").value || "",
      }};
      persist();
      render();
      if (index < samples.length - 1) {{
        window.setTimeout(() => {{
          index += 1;
          render();
        }}, 180);
      }}
    }}

    function updateNotes(value) {{
      const sample = currentRecord();
      const existing = saved[sample.record_id] || {{}};
      saved[sample.record_id] = {{
        ...existing,
        human_notes: value,
      }};
      persist();
    }}

    function csvCell(value) {{
      const text = String(value ?? "");
      return `"${{text.replaceAll('"', '""')}}"`;
    }}

    function exportCsv() {{
      const header = ["review_id", "record_id", "human_decision", "human_notes"];
      const rows = samples.map((sample) => {{
        const state = saved[sample.record_id] || {{}};
        return [
          sample.review_id,
          sample.record_id,
          state.human_decision || "",
          state.human_notes || "",
        ].map(csvCell).join(",");
      }});
      const csv = [header.join(","), ...rows].join("\\n") + "\\n";
      const blob = new Blob([csv], {{ type: "text/csv;charset=utf-8" }});
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = "v1_human_annotations.csv";
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
    }}

    document.querySelectorAll(".decision").forEach((button) => {{
      button.addEventListener("click", () => choose(button.dataset.decision));
    }});
    document.getElementById("prevButton").addEventListener("click", () => {{
      if (index > 0) {{
        index -= 1;
        render();
      }}
    }});
    document.getElementById("nextButton").addEventListener("click", () => {{
      if (index < samples.length - 1) {{
        index += 1;
        render();
      }}
    }});
    document.getElementById("notes").addEventListener("input", (event) => {{
      updateNotes(event.target.value);
    }});
    document.getElementById("exportButton").addEventListener("click", exportCsv);
    document.getElementById("clearButton").addEventListener("click", () => {{
      if (confirm("Clear local pass/fail annotations?")) {{
        saved = {{}};
        persist();
        render();
      }}
    }});
    document.addEventListener("keydown", (event) => {{
      if (event.target && event.target.tagName === "TEXTAREA") {{
        return;
      }}
      if (event.key === "ArrowLeft") {{
        document.getElementById("prevButton").click();
      }} else if (event.key === "ArrowRight") {{
        document.getElementById("nextButton").click();
      }}
    }});
    render();
  </script>
</body>
</html>
"""
    output_path.write_text(document, encoding="utf-8")


def write_review_artifacts(
    vlm_records: Sequence[Mapping[str, Any]],
    output_dir: Path,
    *,
    pass_sample_rate: float,
    seed: int,
) -> List[Dict[str, Any]]:
    write_results_csv(vlm_records, output_dir / CSV_FILENAME)
    review_records = build_human_review_records(
        vlm_records,
        pass_sample_rate=pass_sample_rate,
        seed=seed,
    )
    write_human_review_csv(review_records, output_dir / HUMAN_REVIEW_MANIFEST_FILENAME)
    write_human_annotation_template(
        review_records, output_dir / HUMAN_ANNOTATION_TEMPLATE_FILENAME
    )
    write_human_review_html(
        review_records,
        output_dir / HUMAN_REVIEW_DIRNAME / HUMAN_REVIEW_INDEX_FILENAME,
    )
    return review_records
