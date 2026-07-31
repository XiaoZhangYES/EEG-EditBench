You are describing the source image for an image-editing dataset record.

The original image is the primary source of truth. Use the raw_concept only as a weak dataset label; it may be noisy, abbreviated, or wrong.

concept_id: ${concept_id}
raw_concept: ${raw_concept}

Return valid JSON only. The JSON object must contain exactly these top-level schema keys:
{
  "concept_id": "${concept_id}",
  "raw_concept": "${raw_concept}",
  "main_object_description": "<English description of the main visible object>",
  "semantic_description": "<English description of the object's semantic category, type, role, or domain>",
  "attribute_description": "<English description of the object's visible appearance attributes>",
  "spatial_description": "<English description of the object's position, scale, viewpoint, occlusion, and relation to its surroundings>",
  "background_description": "<English description of the surrounding scene or environment>",
  "editability": {
    "semantic_replacement": {
      "status": "accept | borderline | reject",
      "reason": null
    },
    "attribute_edit": {
      "status": "accept | borderline | reject",
      "reason": null
    },
    "background_edit": {
      "status": "accept | borderline | reject",
      "reason": null
    },
    "removal_edit": {
      "status": "accept | borderline | reject",
      "reason": null
    }
  }
}

Description guidelines:
- main_object_description: Describe the main visible object as it appears in the image.
- semantic_description: Describe what kind of object it is, its broad category, role, or domain. Do not suggest replacements.
- attribute_description: Describe visible attributes such as color, material, texture, shape, size, surface appearance, or other salient appearance cues.
- spatial_description: Describe where the object is in the image, its relative size, viewpoint, occlusion, and how it relates spatially to the scene. Do not output coordinates.
- background_description: Describe the surrounding scene, including the environment, supporting surface, lighting, and major context elements.

Editability guidelines:
- semantic_replacement: Whether the main object is clear and suitable for later replacement with another object while preserving the rest of the image.
- attribute_edit: Whether visible attributes of the main object can be edited while preserving the object's identity.
- background_edit: Whether the background can be edited while preserving the main object.
- removal_edit: Whether the complete main visual subject can be removed while preserving or reconstructing the surrounding scene context.

For each editability status:
- Use "accept" when the edit type is clearly suitable.
- Use "borderline" when the edit type may be usable but has ambiguity, occlusion, small object size, complex structure, difficult boundaries, or high risk of visual artifacts.
- Use "reject" when the edit type is not suitable or cannot be grounded reliably from the image.

For every "accept", set "reason" to null.
For every "borderline" or "reject", provide a concise English reason.

Ground all descriptions only in the original image.
Do not include replacement suggestions. Do not write edit prompts. Do not validate any replacement object.
Do not output bounding boxes, masks, coordinates, polygons, segmentation, or spatial markup.
Do not include any keys outside the specified JSON schema.
