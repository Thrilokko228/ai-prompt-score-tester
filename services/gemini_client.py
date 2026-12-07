"""Google Gemini API client wrapper for AI Prompt Score Tester using `google-genai`."""

from __future__ import annotations

import json
import os
import re
from typing import Any

DEFAULT_TEXT_MODELS: list[str] = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
]


def format_api_error(exc: Exception) -> str:
    parts = [f"{type(exc).__name__}: {exc}"]
    for attr in ("status_code", "code", "status", "details", "response_json"):
        val = getattr(exc, attr, None)
        if val is not None:
            parts.append(f"{attr}={val}")
    return " | ".join(parts)


class GeminiAPIError(Exception):
    """Raised when Gemini API calls fail, return invalid JSON, or lack credentials."""


def _normalize_model_name(name: str) -> str:
    cleaned = name.strip()
    return cleaned[len("models/") :] if cleaned.startswith("models/") else cleaned


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from raw LLM output."""
    text = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise GeminiAPIError(f"Gemini returned invalid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise GeminiAPIError("Expected a JSON object from Gemini.")
    return parsed


class GeminiClientService:
    """Backend-only Google Gen AI SDK wrapper for structured prompt evaluation and rewriting."""

    def __init__(self, api_key: str | None = None) -> None:
        self._explicit_api_key = api_key

    def _get_api_key(self) -> str:
        key = (self._explicit_api_key or os.getenv("GEMINI_API_KEY", "")).strip()
        if not key or key == "your_gemini_api_key_here":
            raise GeminiAPIError(
                "GEMINI_API_KEY is not configured. Add it to your .env file or Hugging Face Space Secrets."
            )
        return key

    def _create_client(self) -> tuple[Any, Any]:
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise GeminiAPIError(
                "The official 'google-genai' package is not installed. Run: pip install google-genai"
            ) from exc
        return genai.Client(api_key=self._get_api_key()), types

    def list_text_models(self) -> list[str]:
        """Discover currently available text generation models."""
        client, _ = self._create_client()
        models: list[str] = []
        try:
            for m in client.models.list():
                name = _normalize_model_name(getattr(m, "name", "") or "")
                if not name:
                    continue
                lower = name.lower()
                if "gemini" in lower and "embedding" not in lower and "imagen" not in lower and "tts" not in lower:
                    models.append(name)
        except GeminiAPIError:
            raise
        except Exception as exc:
            raise GeminiAPIError(f"Failed to list Gemini models: {format_api_error(exc)}") from exc
        return sorted(set(models))

    def test_connection(self) -> dict[str, Any]:
        models = self.list_text_models()
        return {
            "connected": True,
            "models": models,
            "message": f"Connected successfully. Found {len(models)} Gemini text model(s).",
        }

    def generate_structured_json(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        model_name: str | None = None,
        temperature: float = 0.2,
    ) -> dict[str, Any]:
        """Execute a structured JSON generation request and parse the response."""
        model = _normalize_model_name(model_name or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"))
        client, types = self._create_client()
        try:
            response = client.models.generate_content(
                model=model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    response_mime_type="application/json",
                    temperature=temperature,
                ),
            )
        except Exception as exc:
            raise GeminiAPIError(f"Gemini API request failed ({model}): {format_api_error(exc)}") from exc

        raw_text = getattr(response, "text", None) or ""
        if not raw_text:
            candidates = getattr(response, "candidates", None) or []
            for cand in candidates:
                parts = getattr(getattr(cand, "content", None), "parts", None) or []
                raw_text += "".join(getattr(p, "text", "") or "" for p in parts)

        if not raw_text.strip():
            raise GeminiAPIError("Gemini returned an empty response.")

        parsed = extract_json_object(raw_text)
        parsed["_model_used"] = model
        return parsed
