Previous response validation errors:
${errors_json}

Previous response:
${previous_response}

Retry correction rules:
- Correct the schema exactly.
- Return only a JSON object with the single key "edit_prompt".
- The edit_prompt must be a non-empty English string.
- Do not include rationale, status, markdown, or extra fields.
