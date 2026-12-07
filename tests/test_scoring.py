"""Tests for prompt scoring calculations and local diagnostics."""

from __future__ import annotations

import pytest

from utils.scoring import SCORING_PROFILES, compute_overall_score, get_score_band, run_local_diagnostics


def test_compute_overall_score_general_and_image_profiles() -> None:
    gen_raw = {
        "Clarity": 18,
        "Specificity": 16,
        "Context": 15,
        "Completeness": 17,
        "Instruction quality": 19,
    }
    norm, total = compute_overall_score(gen_raw, "General-Purpose")
    assert total == 85
    assert get_score_band(total) == "Excellent"
    assert list(norm.keys()) == SCORING_PROFILES["General-Purpose"]

    img_raw = {
        "clarity": 25,  # clamped to 20
        "specificity": -3,  # clamped to 0
        "context": 12,
        "visual details": 14,
        "composition and style": 15,
    }
    norm_img, total_img = compute_overall_score(img_raw, "Image-Generation")
    assert norm_img["Clarity"] == 20
    assert norm_img["Specificity"] == 0
    assert total_img == 61
    assert get_score_band(total_img) == "Moderate"


def test_compute_overall_score_errors() -> None:
    with pytest.raises(ValueError):
        compute_overall_score({"Clarity": 10}, "Unknown-Profile")
    with pytest.raises(ValueError):
        compute_overall_score({"Clarity": 10}, "General-Purpose")


def test_local_diagnostics_detects_ambiguity_context_and_conflicts() -> None:
    diag = run_local_diagnostics("Write something nice and brief but also an exhaustive 1000 words report.", "General-Purpose")
    assert "nice" in diag["vague_terms"]
    assert "something" in diag["vague_terms"]
    assert len(diag["instruction_conflicts"]) >= 1

    short_img = run_local_diagnostics("A cat", "Image-Generation")
    assert len(short_img["missing_context_flags"]) >= 2
