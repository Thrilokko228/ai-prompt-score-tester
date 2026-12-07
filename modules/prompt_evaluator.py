"""Prompt evaluation engine combining Gemini structured scoring with local diagnostics."""

from __future__ import annotations

import json
from typing import Any

from database.db import DatabaseManager
from services.gemini_client import GeminiClientService
from utils.scoring import SCORING_PROFILES, get_score_band, run_local_diagnostics
from utils.validators import validate_evaluation_payload, validate_prompt_input


class PromptEvaluatorModule:
    """Evaluates prompts out of 100 using General-Purpose or Image-Generation profiles."""

    def __init__(self, db: DatabaseManager, gemini: GeminiClientService) -> None:
        self.db = db
        self.gemini = gemini

    def evaluate(
        self,
        *,
        prompt_text: str,
        category: str = "General AI instructions",
        profile: str = "General-Purpose",
        model_name: str | None = None,
        save_to_history: bool = True,
    ) -> dict[str, Any]:
        cleaned = validate_prompt_input(prompt_text)
        if profile not in SCORING_PROFILES:
            raise ValueError(f"Invalid scoring profile '{profile}'.")

        criteria = SCORING_PROFILES[profile]
        diagnostics = run_local_diagnostics(cleaned, profile)

        system_instruction = (
            "You are a Senior Prompt Engineering Evaluator. Evaluate the user's prompt strictly and objectively "
            "against the specified rubric criteria (each scored 0 to 20). Return ONLY a valid JSON object with keys:\n"
            "- category_scores: object mapping each criterion name exactly to an integer 0..20\n"
            "- score_explanation: concise paragraph explaining why this score was assigned\n"
            "- strengths: list of strings\n"
            "- weaknesses: list of strings\n"
            "- missing_information: list of strings\n"
            "- ambiguities: list of strings\n"
            "- instruction_conflicts: list of strings\n"
            "- improvement_suggestions: list of strings\n"
            "- recommended_structure: string template tailored to this task\n"
            "- optimized_prompt: rewritten higher-quality prompt preserving original intent"
        )
        user_payload = (
            f"Evaluation Profile: {profile}\n"
            f"Target Category: {category}\n"
            f"Required Criteria (each 0-20 points, total 100): {json.dumps(criteria)}\n"
            f"Local Pre-Check Signals: {json.dumps(diagnostics)}\n\n"
            f"Prompt to Evaluate:\n\"\"\"\n{cleaned}\n\"\"\""
        )

        chosen_model = model_name or self.db.get_setting("gemini_model", "gemini-3.5-flash-lite")
        raw_result = self.gemini.generate_structured_json(
            system_instruction=system_instruction,
            user_prompt=user_payload,
            model_name=chosen_model,
            temperature=0.2,
        )
        validated = validate_evaluation_payload(raw_result, profile)
        used_model = str(raw_result.get("_model_used", chosen_model))

        # Merge deterministic local diagnostics with Gemini-detected diagnostics
        merged_conflicts = list(dict.fromkeys([*diagnostics["instruction_conflicts"], *validated["instruction_conflicts"]]))
        validated["instruction_conflicts"] = merged_conflicts
        validated["local_diagnostics"] = diagnostics
        validated["score_band"] = get_score_band(validated["overall_score"])
        validated["prompt_text"] = cleaned
        validated["category"] = category
        validated["profile"] = profile
        validated["model_name"] = used_model

        if save_to_history:
            eval_id = self.db.save_evaluation(
                prompt_text=cleaned,
                category=category,
                profile=profile,
                overall_score=validated["overall_score"],
                category_scores=validated["category_scores"],
                result=validated,
                optimized_prompt=validated["optimized_prompt"],
                model_name=used_model,
            )
            validated["id"] = eval_id

        return validated
