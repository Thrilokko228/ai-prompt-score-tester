"""Tests for PromptEvaluatorModule, PromptOptimizerModule, and PromptComparatorModule."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from database.db import DatabaseManager
from modules.prompt_evaluator import PromptEvaluatorModule
from modules.prompt_optimizer import PromptOptimizerModule


class _StubGemini:
    def __init__(self) -> None:
        self.counter = 0

    def generate_structured_json(self, *, system_instruction: str, user_prompt: str, model_name: str | None = None, temperature: float = 0.2) -> dict[str, Any]:
        self.counter += 1
        if "Optimization Mode" in user_prompt:
            return {
                "optimized_prompt": "Primary optimized prompt with clear audience and format.",
                "alternative_versions": ["Alt 1 concise", "Alt 2 detailed", "Alt 3 creative"],
                "preserved_intent_note": "Original intent preserved.",
                "key_changes": ["Added output structure"],
                "_model_used": model_name or "gemini-3.5-flash-lite",
            }
        base = 17 if "Prompt A" in user_prompt or self.counter == 1 else 14
        return {
            "category_scores": {
                "Clarity": base,
                "Specificity": base - 1,
                "Context": base - 1,
                "Completeness": base - 2,
                "Instruction quality": base,
            },
            "score_explanation": "Clear intent with room for formatting specs.",
            "strengths": ["Clear goal"],
            "weaknesses": ["Needs explicit length limit"],
            "missing_information": ["Target audience"],
            "ambiguities": [],
            "instruction_conflicts": [],
            "improvement_suggestions": ["Specify word count"],
            "recommended_structure": "Role -> Context -> Constraints",
            "optimized_prompt": "Improved version of the prompt.",
            "_model_used": model_name or "gemini-2.5-flash",
        }


def test_evaluator_and_optimizer(tmp_path: Path) -> None:
    db = DatabaseManager(db_path=tmp_path / "ps.db", storage_dir=tmp_path)
    stub = _StubGemini()
    evaluator = PromptEvaluatorModule(db, stub)  # type: ignore[arg-type]
    optimizer = PromptOptimizerModule(db, stub)  # type: ignore[arg-type]

    ev = evaluator.evaluate(
        prompt_text="Summarize quarterly sales data for executives.",
        category="Text generation",
        profile="General-Purpose",
    )
    assert ev["overall_score"] == 81
    assert ev["id"] >= 1

    opt = optimizer.optimize(
        prompt_text="Summarize quarterly sales data.",
        mode="Make it more professional",
        category="Text generation",
    )
    assert len(opt["alternative_versions"]) == 3
    assert len(db.list_prompt_versions()) == 1


def test_comparator_with_plotly(tmp_path: Path) -> None:
    pytest.importorskip("plotly")
    from modules.prompt_comparator import PromptComparatorModule

    db = DatabaseManager(db_path=tmp_path / "ps.db", storage_dir=tmp_path)
    stub = _StubGemini()
    evaluator = PromptEvaluatorModule(db, stub)  # type: ignore[arg-type]
    comparator = PromptComparatorModule(db, evaluator)

    comp = comparator.compare(
        prompt_a="Detailed prompt A with audience and tone.",
        prompt_b="Short prompt B.",
        prompt_c="Moderate prompt C.",
    )
    assert len(comp["results"]) == 3
    bar_fig, radar_fig = comparator.build_comparison_charts(comp)
    assert bar_fig is not None
    assert radar_fig is not None
    assert len(db.list_comparisons()) == 1
