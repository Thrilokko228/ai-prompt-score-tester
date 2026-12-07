"""Curated Prompt Templates library across all 7 prompt categories."""

from __future__ import annotations

from typing import Any

PROMPT_TEMPLATES: list[dict[str, str]] = [
    {
        "title": "Photorealistic Product Hero Shot",
        "category": "AI image generation",
        "profile": "Image-Generation",
        "description": "High-clarity commercial studio prompt with lighting, lens, and composition cues.",
        "template": (
            "A studio hero photograph of a [PRODUCT] resting on a [SURFACE MATERIAL], illuminated by soft "
            "directional key light and subtle warm rim lighting. Captured on an 85mm prime lens at f/2.8 with "
            "shallow depth of field, crisp material textures, clean negative space on the left for typography, "
            "minimalist editorial color grading, no text or watermarks."
        ),
    },
    {
        "title": "Structured Executive Brief",
        "category": "Text generation",
        "profile": "General-Purpose",
        "description": "Produces concise, scannable executive summaries with clear constraints.",
        "template": (
            "Act as a senior strategy analyst. Summarize [TOPIC/DOCUMENT] for an executive audience in under "
            "250 words. Structure the output into three sections: (1) Key Takeaways (3 bullets), "
            "(2) Risks & Trade-offs (2 bullets), and (3) Recommended Next Actions (numbered list). "
            "Use objective, data-grounded language and avoid filler phrases."
        ),
    },
    {
        "title": "High-Converting Campaign Ad Copy",
        "category": "Marketing content",
        "profile": "General-Purpose",
        "description": "Defines target audience, value proposition, tone, and CTA constraints.",
        "template": (
            "Write 3 ad copy variations for [PRODUCT/SERVICE] targeting [AUDIENCE SEGMENT] whose main pain point "
            "is [PAIN POINT]. Each variation must include a hook headline (max 8 words), body copy (max 35 words) "
            "highlighting [KEY BENEFIT], and a clear action-oriented CTA. Tone: confident, empathetic, non-pushy."
        ),
    },
    {
        "title": "Atmospheric Short Scene",
        "category": "Creative writing",
        "profile": "General-Purpose",
        "description": "Guides POV, sensory grounding, pacing, and emotional arc.",
        "template": (
            "Write a 400-word opening scene in third-person limited POV following [CHARACTER] as they arrive at "
            "[SETTING]. Establish mood through three concrete sensory details (sound, light, texture) before "
            "introducing the central tension: [CONFLICT]. Maintain a reflective, restrained literary tone."
        ),
    },
    {
        "title": "E-Commerce Benefit-Driven Listing",
        "category": "Product descriptions",
        "profile": "General-Purpose",
        "description": "Combines scannable features, customer benefits, and technical specs.",
        "template": (
            "Create an e-commerce product description for [PRODUCT NAME] aimed at [BUYER PERSONA]. Include: "
            "(1) a 1-sentence value hook, (2) 4 bullet points pairing each technical feature with a tangible "
            "customer benefit, and (3) a concise 'Who It's For' closing line. Keep claims factual and avoid hype."
        ),
    },
    {
        "title": "LinkedIn Thought-Leadership Carousel",
        "category": "Social media content",
        "profile": "General-Purpose",
        "description": "Builds hook-first social posts optimized for readability and engagement.",
        "template": (
            "Draft a LinkedIn post about [INSIGHT/LESSON] for [TARGET PROFESSIONALS]. Start with a 2-line "
            "contrarian or curiosity-driven hook, follow with 4 short scannable takeaways (1–2 sentences each), "
            "and end with an open discussion question. Keep total length under 180 words and avoid excessive hashtags."
        ),
    },
    {
        "title": "Deterministic Code/Data Extraction Assistant",
        "category": "General AI instructions",
        "profile": "General-Purpose",
        "description": "Specifies role, input boundary, output schema, and edge-case behavior.",
        "template": (
            "You are a precise data extraction assistant. Given the input text below, extract [FIELDS] and "
            "return ONLY valid JSON matching this schema: [SCHEMA]. If a field is missing in the source text, "
            "set its value to null rather than guessing. Do not include explanatory prose outside the JSON."
        ),
    },
]


class PromptTemplatesModule:
    """Provides searchable prompt templates and structure guides."""

    def list_templates(self, category: str = "All") -> list[dict[str, str]]:
        if not category or category == "All":
            return list(PROMPT_TEMPLATES)
        return [t for t in PROMPT_TEMPLATES if t["category"] == category]

    def get_by_title(self, title: str) -> dict[str, Any] | None:
        for t in PROMPT_TEMPLATES:
            if t["title"] == title:
                return t
        return None
