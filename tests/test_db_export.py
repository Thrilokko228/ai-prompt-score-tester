"""Tests for SQLite storage, CSV export, and app startup."""

from __future__ import annotations

from pathlib import Path

import pytest

from database.db import DatabaseManager


def test_db_storage_search_favorites_and_delete(tmp_path: Path) -> None:
    db = DatabaseManager(db_path=tmp_path / "ps.db", storage_dir=tmp_path)
    eid = db.save_evaluation(
        prompt_text="Design a landing page headline for SaaS analytics.",
        category="Marketing content",
        profile="General-Purpose",
        overall_score=82,
        category_scores={"Clarity": 17, "Specificity": 16, "Context": 16, "Completeness": 16, "Instruction quality": 17},
        result={"overall_score": 82},
        optimized_prompt="Optimized SaaS headline prompt",
        model_name="gemini-3.5-flash-lite",
    )
    assert db.toggle_favorite(eid) is True
    assert len(db.list_evaluations(search="SaaS", category="Marketing content", favorites_only=True)) == 1
    assert db.get_summary_stats()["average_score"] == 82.0
    assert db.delete_evaluation(eid) is True
    assert db.get_evaluation(eid) is None


def test_csv_export_and_app_startup(tmp_path: Path) -> None:
    pytest.importorskip("pandas")
    pytest.importorskip("plotly")
    from modules.analytics import AnalyticsModule

    db = DatabaseManager(db_path=tmp_path / "ps.db", storage_dir=tmp_path)
    db.save_evaluation(
        prompt_text="Test prompt for export",
        category="Text generation",
        profile="General-Purpose",
        overall_score=75,
        category_scores={"Clarity": 15, "Specificity": 15, "Context": 15, "Completeness": 15, "Instruction quality": 15},
        result={"overall_score": 75},
        optimized_prompt="Optimized test prompt",
        model_name="gemini-3.5-flash-lite",
    )
    ana = AnalyticsModule(db)
    csv_path = ana.export_evaluations_csv()
    assert Path(csv_path).exists()
    content = Path(csv_path).read_text(encoding="utf-8")
    assert "Test prompt for export" in content

    pytest.importorskip("gradio")
    from app import PromptTesterServices, create_app

    svc = PromptTesterServices(db_path=str(tmp_path / "app.db"), storage_dir=str(tmp_path))
    demo, _ = create_app(svc)
    assert demo is not None
