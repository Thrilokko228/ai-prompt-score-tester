"""Prompt scoring profiles, score aggregation, and local heuristic diagnostics."""

from __future__ import annotations

import re
from typing import Any

PROMPT_CATEGORIES: list[str] = [
    "AI image generation",
    "Text generation",
    "Marketing content",
    "Creative writing",
    "Product descriptions",
    "Social media content",
    "General AI instructions",
]

SCORING_PROFILES: dict[str, list[str]] = {
    "General-Purpose": [
        "Clarity",
        "Specificity",
        "Context",
        "Completeness",
        "Instruction quality",
    ],
    "Image-Generation": [
        "Clarity",
        "Specificity",
        "Context",
        "Visual details",
        "Composition and style",
    ],
}

_VAGUE_TERMS = (
    "nice",
    "good",
    "great",
    "cool",
    "stuff",
    "things",
    "something",
    "somehow",
    "etc",
    "maybe",
    "kind of",
    "sort of",
    "awesome",
)

_CONFLICT_PAIRS = (
    ({"brief", "short", "concise", "one-line", "one sentence"}, {"exhaustive", "comprehensive", "detailed essay", "in-depth report", "1000 words"}),
    ({"photorealistic", "hyperrealistic", "real photo"}, {"cartoon", "anime", "pixel art", "2d illustration"}),
    ({"strictly factual", "no creativity", "literal"}, {"imaginative", "fictional", "invent", "fantasy"}),
    ({"formal", "academic"}, {"slang", "casual meme", "playful emoji"}),
)


def get_score_band(overall_score: int) -> str:
    if overall_score >= 85:
        return "Excellent"
    if overall_score >= 70:
        return "Strong"
    if overall_score >= 50:
        return "Moderate"
    return "Needs Improvement"


def compute_overall_score(raw_scores: dict[str, Any], profile: str) -> tuple[dict[str, int], int]:
    """Clamp per-criterion scores to [0, 20] and sum them into a 0..100 score."""
    if profile not in SCORING_PROFILES:
        raise ValueError(f"Unsupported scoring profile '{profile}'.")

    criteria = SCORING_PROFILES[profile]
    normalized: dict[str, int] = {}
    lower_lookup = {str(k).strip().lower(): v for k, v in raw_scores.items()}

    for criterion in criteria:
        val = raw_scores.get(criterion)
        if val is None:
            val = lower_lookup.get(criterion.lower())
        if val is None:
            raise ValueError(f"Missing criterion score for '{criterion}'.")
        try:
            num = int(round(float(val)))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid score value for '{criterion}': {val}") from exc
        normalized[criterion] = max(0, min(20, num))

    total = sum(normalized.values())
    return normalized, total


def run_local_diagnostics(prompt: str, profile: str) -> dict[str, Any]:
    """Deterministic pre-evaluation diagnostics: completeness, ambiguities, context, conflicts."""
    text = prompt.strip()
    lower = text.lower()
    words = re.findall(r"\b\w+\b", lower)
    word_count = len(words)

    # Ambiguity detector
    found_vague = [term for term in _VAGUE_TERMS if re.search(rf"\b{re.escape(term)}\b", lower)]

    # Missing-context detector
    missing_context_flags: list[str] = []
    if word_count < 8:
        missing_context_flags.append("Prompt is very short (< 8 words); subject context may be underspecified.")
    if profile == "General-Purpose":
        if not any(k in lower for k in ("audience", "for ", "tone", "style", "format", "json", "bullet", "table", "list")):
            missing_context_flags.append("No explicit audience, tone, or output format detected.")
    else:
        if not any(k in lower for k in ("light", "lighting", "sunset", "golden", "studio", "neon", "shadow", "daylight")):
            missing_context_flags.append("No lighting cue detected.")
        if not any(k in lower for k in ("style", "photo", "painting", "3d", "illustration", "anime", "render", "cinematic")):
            missing_context_flags.append("No visual medium or artistic style cue detected.")

    # Instruction conflict detector
    conflicts: list[str] = []
    for set_a, set_b in _CONFLICT_PAIRS:
        hit_a = [w for w in set_a if w in lower]
        hit_b = [w for w in set_b if w in lower]
        if hit_a and hit_b:
            conflicts.append(f"Potential tension between '{hit_a[0]}' and '{hit_b[0]}'.")

    # Completeness heuristic
    checks_passed = 0
    total_checks = 4
    if word_count >= 10:
        checks_passed += 1
    if not found_vague:
        checks_passed += 1
    if len(missing_context_flags) <= 1:
        checks_passed += 1
    if not conflicts:
        checks_passed += 1
    completeness_pct = int(round((checks_passed / total_checks) * 100))

    return {
        "word_count": word_count,
        "completeness_pct": completeness_pct,
        "vague_terms": found_vague,
        "missing_context_flags": missing_context_flags,
        "instruction_conflicts": conflicts,
    }
