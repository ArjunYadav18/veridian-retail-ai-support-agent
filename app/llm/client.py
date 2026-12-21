"""Conditional LLM abstraction with Pydantic v2 validation, timeouts, and retries.

Modes:
1. MOCK_LLM=true: Deterministic offline structured responses for testing & CI.
2. Ollama local inference (default): Configurable model name (`OLLAMA_MODEL`),
   timeout, retry on malformed JSON / Pydantic validation error / transient timeout.
3. Optional cloud fallback: ONLY enabled when `ENABLE_CLOUD_FALLBACK=true` and
   cloud credentials/URL are explicitly configured.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from app.schemas.models import PlannerOutput, SynthesizerOutput

T = TypeVar("T", bound=BaseModel)


class LLMInvocationError(RuntimeError):
    """Raised when an LLM call fails after all configured retries (and fallback if enabled)."""


@dataclass
class LLMCallResult:
    """Validated structured response plus observability telemetry."""

    parsed: BaseModel
    model: str
    provider: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: int
    attempts: int


def _extract_json_blob(raw_text: str) -> str:
    """Extract a JSON object from raw LLM output (tolerating markdown code fences)."""
    text = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        return fence.group(1).strip()
    first = text.find("{")
    last = text.rfind("}")
    if first != -1 and last != -1 and last > first:
        return text[first : last + 1]
    return text


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class LLMClient:
    """Thin, transparent LLM client with strict Pydantic output validation."""

    def __init__(
        self,
        mock_llm: bool = False,
        ollama_base_url: str = "http://localhost:11434",
        ollama_model: str = "qwen2.5:7b-instruct",
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        enable_cloud_fallback: bool = False,
        cloud_api_url: str | None = None,
        cloud_api_key: str | None = None,
        cloud_model: str | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.mock_llm = mock_llm
        self.ollama_base_url = ollama_base_url.rstrip("/")
        self.ollama_model = ollama_model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.enable_cloud_fallback = enable_cloud_fallback
        self.cloud_api_url = cloud_api_url or os.getenv("CLOUD_LLM_API_URL", "")
        self.cloud_api_key = cloud_api_key or os.getenv("CLOUD_LLM_API_KEY", "")
        self.cloud_model = cloud_model or os.getenv("CLOUD_LLM_MODEL", "")
        self._external_http_client = http_client

    @property
    def active_model_name(self) -> str:
        return "mock-llm" if self.mock_llm else self.ollama_model

    def check_health(self) -> dict[str, Any]:
        """Lightweight readiness check for GET /health."""
        if self.mock_llm:
            return {"status": "ok", "provider": "mock", "model": "mock-llm"}
        try:
            with self._get_client() as client:
                resp = client.get(f"{self.ollama_base_url}/api/tags", timeout=3.0)
                if resp.status_code == 200:
                    models = [m.get("name", "") for m in resp.json().get("models", [])]
                    return {
                        "status": "ok",
                        "provider": "ollama",
                        "model": self.ollama_model,
                        "available_models": models,
                        "model_pulled": any(
                            self.ollama_model in m for m in models
                        ),
                    }
                return {"status": "degraded", "provider": "ollama", "http_status": resp.status_code}
        except Exception as exc:
            return {"status": "unreachable", "provider": "ollama", "error": str(exc)}

    def _get_client(self) -> httpx.Client:
        if self._external_http_client is not None:
            return self._external_http_client
        return httpx.Client(timeout=self.timeout_seconds)

    def _call_ollama_once(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[str, int, int]:
        payload = {
            "model": self.ollama_model,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.0},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        client = self._get_client()
        close_after = self._external_http_client is None
        try:
            resp = client.post(
                f"{self.ollama_base_url}/api/chat",
                json=payload,
                timeout=self.timeout_seconds,
            )
            resp.raise_for_status()
            data = resp.json()
        finally:
            if close_after:
                client.close()

        content = str(data.get("message", {}).get("content", ""))
        p_tok = int(data.get("prompt_eval_count") or _estimate_tokens(system_prompt + user_prompt))
        c_tok = int(data.get("eval_count") or _estimate_tokens(content))
        return content, p_tok, c_tok

    def _call_cloud_fallback_once(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[str, int, int]:
        if not self.enable_cloud_fallback:
            raise LLMInvocationError("Cloud fallback is disabled.")
        if not (self.cloud_api_url and self.cloud_api_key and self.cloud_model):
            raise LLMInvocationError("Cloud fallback enabled but CLOUD_LLM_API_URL/KEY/MODEL not configured.")

        payload = {
            "model": self.cloud_model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        client = self._get_client()
        close_after = self._external_http_client is None
        try:
            resp = client.post(
                self.cloud_api_url,
                json=payload,
                headers={"Authorization": f"Bearer {self.cloud_api_key}"},
                timeout=self.timeout_seconds,
            )
            resp.raise_for_status()
            data = resp.json()
        finally:
            if close_after:
                client.close()

        content = str(data["choices"][0]["message"]["content"])
        usage = data.get("usage", {})
        p_tok = int(usage.get("prompt_tokens") or _estimate_tokens(system_prompt + user_prompt))
        c_tok = int(usage.get("completion_tokens") or _estimate_tokens(content))
        return content, p_tok, c_tok

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        mock_payload: dict[str, Any] | None = None,
    ) -> LLMCallResult:
        """Invoke LLM and validate JSON against `response_model` with retries & optional cloud fallback."""
        t0 = time.perf_counter()

        # 1. Deterministic MOCK_LLM=true mode
        if self.mock_llm:
            payload = mock_payload if mock_payload is not None else self._default_mock(response_model, user_prompt)
            parsed = response_model.model_validate(payload)
            p_tok = _estimate_tokens(system_prompt + user_prompt)
            c_tok = _estimate_tokens(parsed.model_dump_json())
            return LLMCallResult(
                parsed=parsed,
                model="mock-llm",
                provider="mock",
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                total_tokens=p_tok + c_tok,
                latency_ms=max(1, int(round((time.perf_counter() - t0) * 1000))),
                attempts=1,
            )

        # 2. Local Ollama with retries on malformed JSON / schema validation / timeout
        total_prompt_tokens = 0
        total_completion_tokens = 0
        last_error: Exception | None = None
        current_user_prompt = user_prompt

        for attempt in range(1, self.max_retries + 2):
            try:
                raw_text, p_tok, c_tok = self._call_ollama_once(system_prompt, current_user_prompt)
                total_prompt_tokens += p_tok
                total_completion_tokens += c_tok
                json_blob = _extract_json_blob(raw_text)
                parsed_obj = response_model.model_validate(json.loads(json_blob))
                return LLMCallResult(
                    parsed=parsed_obj,
                    model=self.ollama_model,
                    provider="ollama",
                    prompt_tokens=total_prompt_tokens,
                    completion_tokens=total_completion_tokens,
                    total_tokens=total_prompt_tokens + total_completion_tokens,
                    latency_ms=max(1, int(round((time.perf_counter() - t0) * 1000))),
                    attempts=attempt,
                )
            except (json.JSONDecodeError, ValidationError) as exc:
                last_error = exc
                current_user_prompt = (
                    f"{user_prompt}\n\n"
                    f"PREVIOUS OUTPUT FAILED VALIDATION ({exc}). "
                    f"Return ONLY a single valid JSON object conforming strictly to schema: "
                    f"{json.dumps(response_model.model_json_schema())}"
                )
            except (httpx.TimeoutException, httpx.HTTPError, ValueError, KeyError) as exc:
                last_error = exc
                if attempt <= self.max_retries:
                    time.sleep(0.05 * attempt)

        # 3. Optional cloud fallback ONLY when explicitly enabled
        if self.enable_cloud_fallback:
            try:
                raw_text, p_tok, c_tok = self._call_cloud_fallback_once(system_prompt, user_prompt)
                total_prompt_tokens += p_tok
                total_completion_tokens += c_tok
                parsed_obj = response_model.model_validate(json.loads(_extract_json_blob(raw_text)))
                return LLMCallResult(
                    parsed=parsed_obj,
                    model=self.cloud_model,
                    provider="cloud_fallback",
                    prompt_tokens=total_prompt_tokens,
                    completion_tokens=total_completion_tokens,
                    total_tokens=total_prompt_tokens + total_completion_tokens,
                    latency_ms=max(1, int(round((time.perf_counter() - t0) * 1000))),
                    attempts=self.max_retries + 2,
                )
            except Exception as exc:
                last_error = exc

        raise LLMInvocationError(
            f"LLM structured call failed after {self.max_retries + 1} attempts: {last_error}"
        )

    @staticmethod
    def _default_mock(response_model: type[T], user_prompt: str) -> dict[str, Any]:
        """Deterministic fallback payload when MOCK_LLM=true and no custom mock_payload was passed."""
        if response_model is PlannerOutput:
            return {
                "question_category": "POLICY",
                "needs_personal_data": False,
                "needs_retrieval": True,
                "search_query": user_prompt[:200],
                "confidence": 0.75,
            }
        if response_model is SynthesizerOutput:
            return {
                "answer": "Based on the authorised Veridian Retail India documents, please see the cited policy section.",
                "explanation": "Synthesized deterministically in MOCK_LLM mode strictly from retrieved evidence.",
                "cited_sources": [],
                "partial_evidence_note": None,
            }
        raise LLMInvocationError(f"No default mock handler for {response_model.__name__}")
