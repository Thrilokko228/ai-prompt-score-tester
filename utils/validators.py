"""Input and structured Gemini JSON validators."""

from __future__ import annotations

from typing import Any

from utils.scoring import SCORING_PROFILES, compute_overall_score


class ValidationError(ValueError):
    """Raised when user input or Gemini JSON output fails schema validation."""


def validate_prompt_input(prompt: str, *, label: str = "Prompt") -> str:
    cleaned = (prompt or "").strip()
    if not cleaned:
        raise ValidationError(f"{label} cannot be empty.")
    if len(cleaned) < 3:
        raise ValidationError(f"{label} is too short (minimum 3 characters).")
    if len(cleaned) > 12000:
        raise ValidationError(f"{label} exceeds maximum length of 12,000 characters.")
    return cleaned


def validate_comparison_prompts(prompt_a: str, prompt_b: str, prompt_c: str = "") -> list[tuple[str, str]]:
    """Validate Prompt A, B, and optional C for comparison."""
    prompts: list[tuple[str, str]] = [
        ("Prompt A", validate_prompt_input(prompt_a, label="Prompt A")),
        ("Prompt B", validate_prompt_input(prompt_b, label="Prompt B")),
    ]
    if (prompt_c or "").strip():
        prompts.append(("Prompt C", validate_prompt_input(prompt_c, label="Prompt C")))
    return prompts


def _ensure_str_list(value: Any, *, default: list[str] | None = None) -> list[str]:
    if isinstance(value, list):
        items = [str(x).strip() for x in value if str(x).strip()]
        return items if items else (default or [])
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return default or []


def validate_evaluation_payload(payload: dict[str, Any], profile: str) -> dict[str, Any]:
    """Validate and normalize Gemini's evaluation JSON against the selected profile."""
    if not isinstance(payload, dict):
        raise ValidationError("Evaluation output must be a JSON object.")
    if profile not in SCORING_PROFILES:
        raise ValidationError(f"Unknown scoring profile: {profile}")

    raw_scores = payload.get("category_scores")
    if not isinstance(raw_scores, dict):
        raise ValidationError("Missing or invalid 'category_scores' object in Gemini response.")

    try:
        normalized_scores, overall = compute_overall_score(raw_scores, profile)
    except ValueError as exc:
        raise ValidationError(str(exc)) from exc

    explanation = str(payload.get("score_explanation", "")).strip()
    optimized = str(payload.get("optimized_prompt", "")).strip()
    structure = str(payload.get("recommended_structure", "")).strip()
    if not explanation:
        raise ValidationError("Missing 'score_explanation' in Gemini response.")
    if not optimized:
        raise ValidationError("Missing 'optimized_prompt' in Gemini response.")

    return {
        "overall_score": overall,
        "category_scores": normalized_scores,
        "score_explanation": explanation,
        "strengths": _ensure_str_list(payload.get("strengths"), default=["No specific strengths noted."]),
        "weaknesses": _ensure_str_list(payload.get("weaknesses"), default=["No major weaknesses noted."]),
        "missing_information": _ensure_str_list(payload.get("missing_information")),
        "ambiguities": _ensure_str_list(payload.get("ambiguities")),
        "instruction_conflicts": _ensure_str_list(payload.get("instruction_conflicts")),
        "improvement_suggestions": _ensure_str_list(
            payload.get("improvement_suggestions"),
            default=["Add explicit target audience, constraints, and expected output format."],
        ),
        "recommended_structure": structure or "Role/Subject -> Context -> Task/Details -> Style/Format -> Constraints",
        "optimized_prompt": optimized,
        "assessment_disclaimer": (
            "Note: This score is an AI-generated prompt quality assessment based on prompt engineering heuristics "
            "and does not guarantee final model output quality."
        ),
    }


def validate_optimization_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize Gemini's prompt optimization JSON."""
    if not isinstance(payload, dict):
        raise ValidationError("Optimization output must be a JSON object.")

    optimized = str(payload.get("optimized_prompt", "")).strip()
    if not optimized:
        raise ValidationError("Missing 'optimized_prompt' in Gemini response.")

    alts = _ensure_str_list(payload.get("alternative_versions"))
    if len(alts) < 3:
        raise ValidationError("Expected 3 alternative prompt versions in Gemini response.")

    return {
        "optimized_prompt": optimized,
        "alternative_versions": alts[:3],
        "preserved_intent_note": str(payload.get("preserved_intent_note", "")).strip()
        or "Preserved the original prompt's core goal and subject.",
        "key_changes": _ensure_str_list(payload.get("key_changes")),
    }
