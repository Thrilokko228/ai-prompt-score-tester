"""Tests for input and JSON validation."""

from __future__ import annotations

import pytest

from utils.validators import (
    ValidationError,
    validate_comparison_prompts,
    validate_evaluation_payload,
    validate_optimization_payload,
    validate_prompt_input,
)


def test_validate_prompt_and_comparison_inputs() -> None:
    assert validate_prompt_input("  Explain quantum tunneling  ") == "Explain quantum tunneling"
    with pytest.raises(ValidationError):
        validate_prompt_input("   ")
    with pytest.raises(ValidationError):
        validate_prompt_input("hi")

    pairs = validate_comparison_prompts("Prompt one text", "Prompt two text", "")
    assert len(pairs) == 2
    pairs3 = validate_comparison_prompts("Prompt one text", "Prompt two text", "Prompt three text")
    assert len(pairs3) == 3


def test_validate_evaluation_and_optimization_payloads() -> None:
    valid_eval = {
        "category_scores": {
            "Clarity": 16,
            "Specificity": 15,
            "Context": 14,
            "Completeness": 15,
            "Instruction quality": 17,
        },
        "score_explanation": "Well structured prompt.",
        "strengths": ["Clear task"],
        "weaknesses": ["Missing format"],
        "missing_information": ["Target audience"],
        "ambiguities": [],
        "instruction_conflicts": [],
        "improvement_suggestions": ["Specify output format"],
        "recommended_structure": "Role -> Context -> Output",
        "optimized_prompt": "Act as a technical writer...",
    }
    validated = validate_evaluation_payload(valid_eval, "General-Purpose")
    assert validated["overall_score"] == 77
    assert "does not guarantee" in validated["assessment_disclaimer"]

    with pytest.raises(ValidationError):
        validate_evaluation_payload({"category_scores": {}}, "General-Purpose")

    valid_opt = {
        "optimized_prompt": "Improved prompt",
        "alternative_versions": ["V1", "V2", "V3"],
        "preserved_intent_note": "Kept goal intact.",
        "key_changes": ["Added constraints"],
    }
    opt = validate_optimization_payload(valid_opt)
    assert len(opt["alternative_versions"]) == 3

    with pytest.raises(ValidationError):
        validate_optimization_payload({"optimized_prompt": "x", "alternative_versions": ["only one"]})
