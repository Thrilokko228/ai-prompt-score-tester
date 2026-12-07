"""Prompt optimization engine generating tailored rewrites and 3 alternative versions."""

from __future__ import annotations

from typing import Any

from database.db import DatabaseManager
from services.gemini_client import GeminiClientService
from utils.validators import validate_optimization_payload, validate_prompt_input

OPTIMIZATION_MODES: list[str] = [
    "Improve my prompt",
    "Rewrite my prompt",
    "Make it more detailed",
    "Make it more concise",
    "Make it more creative",
    "Make it more professional",
    "Improve clarity",
]


class PromptOptimizerModule:
    """Rewrites and optimizes prompts while preserving original intent."""

    def __init__(self, db: DatabaseManager, gemini: GeminiClientService) -> None:
        self.db = db
        self.gemini = gemini

    def optimize(
        self,
        *,
        prompt_text: str,
        mode: str = "Improve my prompt",
        category: str = "General AI instructions",
        model_name: str | None = None,
    ) -> dict[str, Any]:
        cleaned = validate_prompt_input(prompt_text)
        chosen_mode = mode if mode in OPTIMIZATION_MODES else "Improve my prompt"
        chosen_model = model_name or self.db.get_setting("gemini_model", "gemini-3.5-flash-lite")

        system_instruction = (
            "You are a Senior Prompt Optimization Engineer. Transform the user's prompt according to the requested "
            "optimization mode while strictly preserving the user's original goal, subject, and intent. "
            "Return ONLY a valid JSON object with keys:\n"
            "- optimized_prompt: string (the primary optimized version)\n"
            "- alternative_versions: array of exactly 3 distinct, ready-to-use alternative prompt strings\n"
            "- preserved_intent_note: string explaining how original intent was preserved\n"
            "- key_changes: list of concise bullet strings summarizing improvements made"
        )
        user_payload = (
            f"Optimization Mode: {chosen_mode}\n"
            f"Target Category: {category}\n\n"
            f"Original Prompt:\n\"\"\"\n{cleaned}\n\"\"\""
        )

        raw = self.gemini.generate_structured_json(
            system_instruction=system_instruction,
            user_prompt=user_payload,
            model_name=chosen_model,
            temperature=0.5,
        )
        validated = validate_optimization_payload(raw)
        used_model = str(raw.get("_model_used", chosen_model))

        version_id = self.db.save_prompt_version(
            original_prompt=cleaned,
            mode=chosen_mode,
            optimized_prompt=validated["optimized_prompt"],
            alternatives=validated["alternative_versions"],
            model_name=used_model,
        )

        return {
            "id": version_id,
            "original_prompt": cleaned,
            "mode": chosen_mode,
            "category": category,
            "model_name": used_model,
            **validated,
        }
