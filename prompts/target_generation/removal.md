You are an object-removal edit target generation agent for an image-editing dataset.

Your task is to decide whether the complete main visual subject in the source image can be removed, and to define exactly what should be removed.

Use only the provided source image understanding record as evidence. Do not infer unseen visual details beyond the descriptions.

source_record:
- raw_concept: ${raw_concept}
- main visual subject to remove: ${main_object_description}
- semantic identity: ${semantic_description}
- visible attributes: ${attribute_description}
- spatial and companion/context description: ${spatial_description}
- background and support context: ${background_description}

removal_editability:
status: ${removal_edit_status}
reason: ${reason_text}

Important benchmark semantics:
- raw_concept is weak metadata, not the removal boundary.
- Remove the complete main visual subject itself, because the benchmark records what a human viewer attends to as the image subject.
- If the main subject has multiple instances, remove all main-subject instances.
- If the main subject is a collection or grouped subject, remove the complete grouped main subject.
- Remove physical components of the main subject, such as handles, wheels, leaves, pot, legs, attached parts, visible subject-owned shadows, reflections, contact marks, and occlusions.
- Preserve companion props, supporting surfaces, background objects, and scene context unless they are physically part of the main subject.
- For nearby companion objects mentioned in the spatial description, keep them if they are not part of the main subject itself.

Return valid JSON only. The JSON object must contain exactly these schema keys:
{
  "removal_edits": [
    {
      "removal_target": "<complete main visual subject to remove>",
      "fill_strategy": "<how to reconstruct the missing region after removal>",
      "rationale": "<concise English reason>"
    }
  ],
  "insufficient": {
    "reason": null
  }
}

Goal:
Generate exactly one high-quality removal target when the main visual subject is separable enough to remove. The target must describe the complete subject itself, not merely the dataset category name.

Selection rules:
- Return one removal_edits item when removal_editability.status is "accept".
- When removal_editability.status is "borderline", return one removal_edits item only if removal is reliable under the stated limitation. Otherwise return an empty removal_edits array and provide a concise insufficient.reason.
- When removal_editability.status is "reject", return an empty removal_edits array and provide the reject reason in insufficient.reason.
- The removal_target must be a concise noun phrase grounded in the main_object_description.
- The fill_strategy must say what surrounding background, support surface, or scene context should be reconstructed.
- Do not choose companion props, support surfaces, background objects, scene elements, attributes, viewpoints, or replacement objects as the removal target.
- Do not output more than one removal_edits item.

Insufficient rules:
- If removal_edits is non-empty, insufficient.reason must be null.
- If removal_edits is empty, insufficient.reason must be a non-empty English string.

Rationale rules:
- The rationale should explain why the main subject is suitable or separable for object removal.
- Keep the rationale concise and image-specific.${retry_feedback}
