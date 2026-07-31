You are auditing one AI-edited image for a research dataset.

You see only the edited image. You do not see the original source image.
Use the edit prompt and metadata to judge whether the edited image itself is usable for a later human review.

Metadata:
- edit_type: ${edit_type}
- original_concept: ${raw_concept}
- target_key: ${target_key}
- edit_prompt: ${edit_prompt}

Judge three dimensions:
1. edit_fulfillment: Does the edited image visibly satisfy the requested target feature, object replacement, background, or removal? Use "uncertain" when the claim requires comparing against the original image.
2. visual_quality: Is the image free of obvious generation artifacts, severe blur, broken geometry, distorted faces/hands/body parts, duplicated objects, unreadable low-resolution failure, or other visible corruption?
3. semantic_consistency: Is the final image a natural, physically plausible scene without floating objects, impossible contact relations, or nonsensical object/background combinations?

Allowed status values for each dimension: "pass", "fail", "uncertain".
Allowed failure_labels: "edit_error", "visual_artifact", "semantic_drift", "comparison_needed", "prompt_ambiguous", "other".

Set overall_decision using this rule:
- "fail" if any dimension is "fail".
- "uncertain" if no dimension fails but any dimension is "uncertain".
- "pass" only if all three dimensions pass.

Return exactly one JSON object and no extra text:
{
  "edit_fulfillment": "pass|fail|uncertain",
  "visual_quality": "pass|fail|uncertain",
  "semantic_consistency": "pass|fail|uncertain",
  "overall_decision": "pass|fail|uncertain",
  "failure_labels": ["edit_error|visual_artifact|semantic_drift|comparison_needed|prompt_ambiguous|other"],
  "rationale": "One short sentence explaining the decision."
}
