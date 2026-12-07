"""SQLite persistence layer for AI Prompt Score Tester."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

DEFAULT_SETTINGS: dict[str, str] = {
    "gemini_model": os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
    "default_profile": "General-Purpose",
    "default_category": "General AI instructions",
}


def resolve_storage_dir(explicit_dir: str | Path | None = None) -> tuple[Path, bool, str]:
    if explicit_dir is not None:
        path = Path(explicit_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path, False, f"Using configured storage directory: {path}"

    env_dir = os.getenv("STORAGE_DIR", "").strip()
    if env_dir:
        path = Path(env_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path, str(path).startswith("/data"), f"Using STORAGE_DIR path: {path}"

    hf_persistent = Path("/data")
    if hf_persistent.exists() and hf_persistent.is_dir() and os.access(hf_persistent, os.W_OK):
        app_dir = hf_persistent / "ai-prompt-score-tester"
        app_dir.mkdir(parents=True, exist_ok=True)
        return app_dir, True, f"Hugging Face Persistent Storage detected at {app_dir}"

    local_dir = Path(__file__).resolve().parent.parent / "data"
    local_dir.mkdir(parents=True, exist_ok=True)
    return (
        local_dir,
        False,
        f"Using local directory ({local_dir}). Hugging Face Spaces without Persistent Storage resets disk on restart.",
    )


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


class DatabaseManager:
    """Parameterized SQLite storage for prompt evaluations, versions, comparisons, and settings."""

    def __init__(self, db_path: str | Path | None = None, storage_dir: str | Path | None = None) -> None:
        resolved_dir, is_persistent, storage_note = resolve_storage_dir(storage_dir)
        self.storage_dir = resolved_dir
        self.exports_dir = self.storage_dir / "exports"
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        self.is_persistent_storage = is_persistent
        self.storage_note = storage_note
        self.db_path = Path(db_path) if db_path is not None else (self.storage_dir / "prompt_scores.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS prompt_evaluations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prompt_text TEXT NOT NULL,
                    category TEXT NOT NULL,
                    profile TEXT NOT NULL,
                    overall_score INTEGER NOT NULL,
                    category_scores_json TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    optimized_prompt TEXT DEFAULT '',
                    model_name TEXT NOT NULL,
                    is_favorite INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_eval_created ON prompt_evaluations(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_eval_cat ON prompt_evaluations(category);

                CREATE TABLE IF NOT EXISTS prompt_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    original_prompt TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    optimized_prompt TEXT NOT NULL,
                    alternatives_json TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS prompt_comparisons (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    profile TEXT NOT NULL,
                    category TEXT NOT NULL,
                    prompts_json TEXT NOT NULL,
                    comparison_json TEXT NOT NULL,
                    recommended_label TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS user_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            now = _utc_now()
            for key, value in DEFAULT_SETTINGS.items():
                conn.execute(
                    "INSERT OR IGNORE INTO user_settings (key, value, updated_at) VALUES (?, ?, ?)",
                    (key, value, now),
                )

    def save_evaluation(
        self,
        *,
        prompt_text: str,
        category: str,
        profile: str,
        overall_score: int,
        category_scores: dict[str, int],
        result: dict[str, Any],
        optimized_prompt: str,
        model_name: str,
        is_favorite: bool = False,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO prompt_evaluations (
                    prompt_text, category, profile, overall_score,
                    category_scores_json, result_json, optimized_prompt,
                    model_name, is_favorite, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    prompt_text,
                    category,
                    profile,
                    int(overall_score),
                    json.dumps(category_scores),
                    json.dumps(result),
                    optimized_prompt,
                    model_name,
                    1 if is_favorite else 0,
                    _utc_now(),
                ),
            )
            return int(cur.lastrowid)

    def _row_to_eval(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["category_scores"] = json.loads(d.get("category_scores_json") or "{}")
        d["result"] = json.loads(d.get("result_json") or "{}")
        d["is_favorite"] = bool(d.get("is_favorite", 0))
        return d

    def get_evaluation(self, eval_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM prompt_evaluations WHERE id = ?", (eval_id,)).fetchone()
            return self._row_to_eval(row) if row else None

    def list_evaluations(
        self,
        *,
        search: str = "",
        category: str = "All",
        favorites_only: bool = False,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM prompt_evaluations WHERE 1=1"
        params: list[Any] = []
        if search.strip():
            like = f"%{search.strip()}%"
            query += " AND (prompt_text LIKE ? OR optimized_prompt LIKE ? OR category LIKE ?)"
            params.extend([like, like, like])
        if category and category != "All":
            query += " AND category = ?"
            params.append(category)
        if favorites_only:
            query += " AND is_favorite = 1"
        query += " ORDER BY id DESC LIMIT ?"
        params.append(int(limit))
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [self._row_to_eval(r) for r in rows]

    def toggle_favorite(self, eval_id: int) -> bool | None:
        rec = self.get_evaluation(eval_id)
        if not rec:
            return None
        new_val = not rec["is_favorite"]
        with self._connect() as conn:
            conn.execute(
                "UPDATE prompt_evaluations SET is_favorite = ? WHERE id = ?",
                (1 if new_val else 0, eval_id),
            )
        return new_val

    def delete_evaluation(self, eval_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM prompt_evaluations WHERE id = ?", (eval_id,))
            return cur.rowcount > 0

    def save_prompt_version(
        self,
        *,
        original_prompt: str,
        mode: str,
        optimized_prompt: str,
        alternatives: list[str],
        model_name: str,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO prompt_versions (
                    original_prompt, mode, optimized_prompt, alternatives_json, model_name, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (original_prompt, mode, optimized_prompt, json.dumps(alternatives), model_name, _utc_now()),
            )
            return int(cur.lastrowid)

    def list_prompt_versions(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM prompt_versions ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["alternatives"] = json.loads(d.get("alternatives_json") or "[]")
                out.append(d)
            return out

    def save_comparison(
        self,
        *,
        profile: str,
        category: str,
        prompts: dict[str, str],
        comparison: dict[str, Any],
        recommended_label: str,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO prompt_comparisons (
                    profile, category, prompts_json, comparison_json, recommended_label, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    profile,
                    category,
                    json.dumps(prompts),
                    json.dumps(comparison),
                    recommended_label,
                    _utc_now(),
                ),
            )
            return int(cur.lastrowid)

    def list_comparisons(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM prompt_comparisons ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["prompts"] = json.loads(d.get("prompts_json") or "{}")
                d["comparison"] = json.loads(d.get("comparison_json") or "{}")
                out.append(d)
            return out

    def get_setting(self, key: str, default: str = "") -> str:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM user_settings WHERE key = ?", (key,)).fetchone()
            return str(row["value"]) if row else default

    def get_all_settings(self) -> dict[str, str]:
        settings = dict(DEFAULT_SETTINGS)
        with self._connect() as conn:
            for r in conn.execute("SELECT key, value FROM user_settings").fetchall():
                settings[r["key"]] = r["value"]
        return settings

    def update_settings(self, updates: dict[str, Any]) -> dict[str, str]:
        now = _utc_now()
        with self._connect() as conn:
            for k, v in updates.items():
                conn.execute(
                    """
                    INSERT INTO user_settings (key, value, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value = excluded.value,
                        updated_at = excluded.updated_at
                    """,
                    (k, str(v), now),
                )
        return self.get_all_settings()

    def get_summary_stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) AS c FROM prompt_evaluations").fetchone()["c"]
            favs = conn.execute("SELECT COUNT(*) AS c FROM prompt_evaluations WHERE is_favorite = 1").fetchone()["c"]
            avg_row = conn.execute("SELECT AVG(overall_score) AS a FROM prompt_evaluations").fetchone()
            avg_score = round(float(avg_row["a"]), 1) if avg_row["a"] is not None else 0.0
            versions = conn.execute("SELECT COUNT(*) AS c FROM prompt_versions").fetchone()["c"]
            comparisons = conn.execute("SELECT COUNT(*) AS c FROM prompt_comparisons").fetchone()["c"]
        return {
            "total_evaluations": total,
            "favorite_prompts": favs,
            "average_score": avg_score,
            "total_versions": versions,
            "total_comparisons": comparisons,
        }
