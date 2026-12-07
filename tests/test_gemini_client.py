"""Tests for GeminiClientService JSON extraction and API error handling."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from services.gemini_client import GeminiAPIError, GeminiClientService, extract_json_object


def test_extract_json_object_variants() -> None:
    obj = extract_json_object('```json\n{"overall": 80}\n```')
    assert obj == {"overall": 80}

    with pytest.raises(GeminiAPIError, match="invalid JSON"):
        extract_json_object("not valid json")


def test_missing_key_and_api_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    svc = GeminiClientService(api_key="")
    with pytest.raises(GeminiAPIError, match="GEMINI_API_KEY"):
        svc._get_api_key()

    svc2 = GeminiClientService(api_key="test-key")
    fake_models = SimpleNamespace(
        generate_content=lambda **kw: SimpleNamespace(text='{"ok": true}'),
        list=lambda: [SimpleNamespace(name="models/gemini-3.5-flash-lite")],
    )
    monkeypatch.setattr(svc2, "_create_client", lambda: (SimpleNamespace(models=fake_models), SimpleNamespace(GenerateContentConfig=lambda **kw: kw)))

    conn = svc2.test_connection()
    assert conn["connected"] is True
    assert "gemini-3.5-flash-lite" in conn["models"]

    res = svc2.generate_structured_json(system_instruction="sys", user_prompt="usr")
    assert res["ok"] is True
