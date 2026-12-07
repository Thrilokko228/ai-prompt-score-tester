"""Analytics charts and CSV export utilities using Plotly and Pandas."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go

from database.db import DatabaseManager


class AnalyticsModule:
    """Generates evaluation analytics charts and CSV exports."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def build_score_trend_chart(self) -> go.Figure:
        evals = list(reversed(self.db.list_evaluations(limit=100)))
        fig = go.Figure()
        if evals:
            fig.add_trace(
                go.Scatter(
                    x=list(range(1, len(evals) + 1)),
                    y=[e["overall_score"] for e in evals],
                    mode="lines+markers",
                    name="Overall Score",
                    line=dict(color="#6366f1", width=2.5),
                    text=[f"{e['category']} ({e['profile']})" for e in evals],
                )
            )
            fig.update_layout(
                title="Prompt Quality Score Progression",
                xaxis_title="Evaluation Sequence",
                yaxis=dict(title="Score (0–100)", range=[0, 105]),
                template="plotly_white",
                height=320,
            )
        else:
            fig.add_annotation(
                text="Evaluate prompts to visualize score trends over time.",
                xref="paper",
                yref="paper",
                x=0.5,
                y=0.5,
                showarrow=False,
            )
            fig.update_layout(title="Prompt Quality Score Progression", template="plotly_white", height=320)
        return fig

    def build_category_average_chart(self) -> go.Figure:
        evals = self.db.list_evaluations(limit=500)
        fig = go.Figure()
        if evals:
            df = pd.DataFrame([{"category": e["category"], "score": e["overall_score"]} for e in evals])
            grouped = df.groupby("category", as_index=False)["score"].mean().sort_values("score", ascending=False)
            fig.add_trace(
                go.Bar(
                    x=grouped["category"].tolist(),
                    y=[round(v, 1) for v in grouped["score"].tolist()],
                    marker_color="#10b981",
                )
            )
            fig.update_layout(
                title="Average Prompt Score by Category",
                xaxis_title="Category",
                yaxis=dict(title="Avg Score", range=[0, 105]),
                template="plotly_white",
                height=320,
            )
        else:
            fig.add_annotation(
                text="No category data yet.",
                xref="paper",
                yref="paper",
                x=0.5,
                y=0.5,
                showarrow=False,
            )
            fig.update_layout(title="Average Prompt Score by Category", template="plotly_white", height=320)
        return fig

    def export_evaluations_csv(
        self,
        *,
        search: str = "",
        category: str = "All",
        favorites_only: bool = False,
        output_path: str | Path | None = None,
    ) -> str:
        records = self.db.list_evaluations(
            search=search,
            category=category,
            favorites_only=favorites_only,
            limit=1000,
        )
        rows: list[dict[str, Any]] = []
        for r in records:
            rows.append(
                {
                    "id": r["id"],
                    "created_at": r["created_at"],
                    "category": r["category"],
                    "profile": r["profile"],
                    "overall_score": r["overall_score"],
                    "category_scores": str(r["category_scores"]),
                    "is_favorite": r["is_favorite"],
                    "model_name": r["model_name"],
                    "prompt_text": r["prompt_text"],
                    "optimized_prompt": r["optimized_prompt"],
                }
            )

        columns = [
            "id",
            "created_at",
            "category",
            "profile",
            "overall_score",
            "category_scores",
            "is_favorite",
            "model_name",
            "prompt_text",
            "optimized_prompt",
        ]
        df = pd.DataFrame(rows, columns=columns)
        if output_path is not None:
            dest = Path(output_path)
        else:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            dest = self.db.exports_dir / f"prompt_evaluations_{stamp}.csv"
        dest.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(dest, index=False, encoding="utf-8")
        return str(dest)
