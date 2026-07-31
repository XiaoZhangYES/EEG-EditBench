Previous response validation errors:
${errors_json}

Previous response:
${previous_response}${rejected_block}

Retry correction rules:
- Your previous response was rejected by an exact validator. Correct it; do not repeat it.
- Do not reuse any rejected concept string.
- Every `concept` value must be copied verbatim from allowed_replacement_concepts.
- If a replacement you want is absent from allowed_replacement_concepts, do not output it.
- If no exact allowed concept remains for a level, return an empty array for that level and add the matching insufficient_levels item.
