"""Prompt comparison engine for evaluating Prompt A, B, and C side by side."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go

from database.db import DatabaseManager
from modules.prompt_evaluator import PromptEvaluatorModule
from utils.scoring import SCORING_PROFILES
from utils.validators import validate_comparison_prompts


class PromptComparatorModule:
    """Evaluates and compares 2 or 3 prompt versions under a single rubric."""

    def __init__(self, db: DatabaseManager, evaluator: PromptEvaluatorModule) -> None:
        self.db = db
        self.evaluator = evaluator

    def compare(
        self,
        *,
        prompt_a: str,
        prompt_b: str,
        prompt_c: str = "",
        category: str = "General AI instructions",
        profile: str = "General-Purpose",
        model_name: str | None = None,
    ) -> dict[str, Any]:
        items = validate_comparison_prompts(prompt_a, prompt_b, prompt_c)
        results: list[dict[str, Any]] = []

        for label, text in items:
            res = self.evaluator.evaluate(
                prompt_text=text,
                category=category,
                profile=profile,
                model_name=model_name,
                save_to_history=False,
            )
            res["label"] = label
            results.append(res)

        ranked = sorted(results, key=lambda r: r["overall_score"], reverse=True)
        top = ranked[0]
        runner_up = ranked[1]
        margin = top["overall_score"] - runner_up["overall_score"]

        if margin <= 3:
            recommended_label = f"{top['label']} (Narrow Margin — Virtual Tie)"
            explanation = (
                f"{top['label']} scored {top['overall_score']}/100 compared to {runner_up['label']}'s "
                f"{runner_up['overall_score']}/100 (a {margin}-point difference). Small AI rubric differences "
                f"are NOT statistically significant; inspect category strengths and test both with your target model."
            )
        else:
            recommended_label = top["label"]
            explanation = (
                f"{top['label']} scored highest at {top['overall_score']}/100 (+{margin} points ahead of "
                f"{runner_up['label']} at {runner_up['overall_score']}/100). "
                f"Key advantages: {'; '.join(top['strengths'][:2])}. "
                "Note: Rubric scores are AI quality assessments rather than formal statistical tests."
            )

        summary_payload = {
            "profile": profile,
            "category": category,
            "results": results,
            "recommended_label": recommended_label,
            "explanation": explanation,
            "margin": margin,
        }

        self.db.save_comparison(
            profile=profile,
            category=category,
            prompts={lbl: txt for lbl, txt in items},
            comparison={
                "scores": {r["label"]: r["overall_score"] for r in results},
                "category_scores": {r["label"]: r["category_scores"] for r in results},
                "recommended_label": recommended_label,
            },
            recommended_label=recommended_label,
        )

        return summary_payload

    @staticmethod
    def build_comparison_charts(comparison: dict[str, Any]) -> tuple[go.Figure, go.Figure]:
        results = comparison.get("results", [])
        profile = comparison.get("profile", "General-Purpose")
        criteria = SCORING_PROFILES.get(profile, SCORING_PROFILES["General-Purpose"])
        colors = ["#6366f1", "#10b981", "#f59e0b"]

        # 1. Grouped category bar chart
        bar_fig = go.Figure()
        for idx, res in enumerate(results):
            bar_fig.add_trace(
                go.Bar(
                    name=f"{res['label']} ({res['overall_score']}/100)",
                    x=criteria,
                    y=[res["category_scores"].get(c, 0) for c in criteria],
                    marker_color=colors[idx % len(colors)],
                )
            )
        bar_fig.update_layout(
            title="Category-Wise Score Comparison (Out of 20 per Criterion)",
            barmode="group",
            yaxis=dict(range=[0, 20], title="Score"),
            template="plotly_white",
            height=360,
        )

        # 2. Radar chart
        radar_fig = go.Figure()
        theta = [*criteria, criteria[0]]
        for idx, res in enumerate(results):
            vals = [res["category_scores"].get(c, 0) for c in criteria]
            vals.append(vals[0])
            radar_fig.add_trace(
                go.Scatterpolar(
                    r=vals,
                    theta=theta,
                    fill="toself",
                    name=res["label"],
                    line_color=colors[idx % len(colors)],
                )
            )
        radar_fig.update_layout(
            title="Multi-Dimensional Prompt Profile",
            polar=dict(radialaxis=dict(visible=True, range=[0, 20])),
            template="plotly_white",
            height=360,
        )
        return bar_fig, radar_fig
