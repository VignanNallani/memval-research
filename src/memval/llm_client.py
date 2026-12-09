"""Provider-agnostic LLM client with JSONL telemetry logging, retries, and mock mode."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import httpx
from dotenv import load_dotenv

load_dotenv()

MockHandler = Callable[[str, str], str]

TEMPORAL_MARKERS = (
    "moved",
    "now",
    "switched",
    "started",
    "no longer",
    "stopped",
    "used to",
    "recently",
    "last week",
    "last month",
    "this week",
    "changed to",
    "upgraded to",
    "quit",
    "graduated",
)

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "have",
    "i",
    "in",
    "is",
    "it",
    "my",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "this",
    "to",
    "user",
    "user's",
    "was",
    "with",
}


@dataclass(frozen=True)
class LLMResponse:
    """Normalized response returned by LLMClient."""

    content: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    provider: str
    model: str


def _estimate_tokens(text: str) -> int:
    """Approximate token count for mock/fallback telemetry."""
    if not text:
        return 0
    return max(1, len(text.split()))


def _redact_secret(message: str, secret: str) -> str:
    """Remove a configured API key from text before writing telemetry."""
    if secret:
        return message.replace(secret, "[REDACTED]")
    return message


def _tokenize_content(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return {t for t in tokens if t not in STOPWORDS}


def _default_mock_validator_response(user_prompt: str) -> str:
    """Deterministic offline mock for validator classification prompts."""
    memories: list[str] = []
    new_stmt = ""

    mem_section = re.search(
        r"Existing memories:\s*(.*?)\s*New statement:",
        user_prompt,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if mem_section:
        for line in mem_section.group(1).splitlines():
            match = re.match(r"^\s*\[(\d+)\]\s*(.+?)\s*$", line)
            if match:
                memories.append(match.group(2))

    stmt_match = re.search(
        r"New statement:\s*(.+?)(?:\n\n|\Z)",
        user_prompt,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if stmt_match:
        new_stmt = stmt_match.group(1).strip().strip('"')

    if not memories:
        return json.dumps(
            {
                "label": "unrelated",
                "target_memory_index": None,
                "reasoning": "[MOCK] No existing memories; adding new statement.",
            }
        )

    stmt_lower = new_stmt.lower()
    stmt_tokens = _tokenize_content(new_stmt)

    best_idx = 0
    best_overlap = 0.0
    for idx, mem in enumerate(memories):
        mem_tokens = _tokenize_content(mem)
        union = stmt_tokens | mem_tokens
        overlap = len(stmt_tokens & mem_tokens) / len(union) if union else 0.0
        if overlap > best_overlap:
            best_overlap = overlap
            best_idx = idx

    # Heuristic domain/attribute keyword match for explicit update/contradiction vs unrelated
    conflict_groups = (
        {"live", "lives", "reside", "city", "moved"},
        {"work", "works", "employed", "company", "job", "engineer", "analyst", "started", "corp", "labs", "bank"},
        {"vegan", "vegetarian", "meat", "bacon", "steak", "salmon", "diet", "meal", "dinner"},
        {"pet", "pets", "dog", "cat", "rabbit", "allergic", "allergy"},
        {"language", "native", "speaks"},
        {"editor", "ide", "programming", "python", "rust", "pycharm", "neovim", "vscode", "cursor", "emacs", "sublime", "zed"},
    )
    mem_lower_tokens = set(re.findall(r"[a-z0-9]+", memories[best_idx].lower()))
    stmt_all_tokens = set(re.findall(r"[a-z0-9]+", stmt_lower))

    best_domain_idx = best_idx
    same_domain = False
    for idx, mem in enumerate(memories):
        m_tokens = set(re.findall(r"[a-z0-9]+", mem.lower()))
        if any((group & m_tokens) and (group & stmt_all_tokens) for group in conflict_groups):
            same_domain = True
            best_domain_idx = idx
            break

    target_idx = best_domain_idx if same_domain and best_overlap == 0.0 else best_idx
    has_temporal = any(marker in stmt_lower for marker in TEMPORAL_MARKERS)
    if has_temporal and (best_overlap >= 0.05 or same_domain):
        return json.dumps(
            {
                "label": "update",
                "target_memory_index": target_idx,
                "reasoning": "[MOCK] Detected temporal-change marker with related existing memory.",
            }
        )

    if best_overlap >= 0.45:
        return json.dumps(
            {
                "label": "duplicate",
                "target_memory_index": best_idx,
                "reasoning": "[MOCK] High token overlap without temporal-change marker.",
            }
        )

    if same_domain or best_overlap >= 0.12:
        return json.dumps(
            {
                "label": "contradiction",
                "target_memory_index": target_idx,
                "reasoning": "[MOCK] Overlapping attribute/domain without temporal marker.",
            }
        )

    return json.dumps(
        {
            "label": "unrelated",
            "target_memory_index": None,
            "reasoning": "[MOCK] Different attribute from existing memories.",
        }
    )


class LLMClient:
    """Provider-agnostic LLM wrapper with retries, telemetry logging, and mock mode."""

    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        log_path: str | Path | None = None,
        max_retries: int = 3,
        retry_delay: float = 0.5,
        timeout: float = 30.0,
        mock_fn: MockHandler | None = None,
    ) -> None:
        self.provider = (provider or os.getenv("LLM_PROVIDER") or "mock").strip().lower()
        default_model = "mock-deterministic-v1" if self.provider == "mock" else ""
        self.model = (model if model is not None else os.getenv("LLM_MODEL") or default_model).strip()
        self.api_key = (api_key if api_key is not None else os.getenv("LLM_API_KEY") or "").strip()
        self.log_path = Path(log_path or os.getenv("LLM_LOG_PATH") or "logs/llm_calls.jsonl")
        self.max_retries = max(1, max_retries)
        self.retry_delay = retry_delay
        self.timeout = timeout
        self.mock_fn = mock_fn

        if self.provider != "mock" and not self.api_key:
            raise ValueError(
                f"LLM_API_KEY is required when LLM_PROVIDER='{self.provider}'. "
                "Set LLM_PROVIDER=mock for offline runs."
            )

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        json_mode: bool = False,
        call_type: str = "classification",
    ) -> LLMResponse:
        """Execute a completion call with retries and JSONL telemetry logging."""
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            start = time.perf_counter()
            try:
                content, in_tok, out_tok = self._dispatch(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=temperature,
                    json_mode=json_mode,
                    call_type=call_type,
                )
                latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
                response = LLMResponse(
                    content=content,
                    latency_ms=latency_ms,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    provider=self.provider,
                    model=self.model or self.provider,
                )
                self._log_call(
                    call_type=call_type,
                    temperature=temperature,
                    latency_ms=latency_ms,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    status="ok",
                    attempt=attempt,
                )
                return response
            except Exception as exc:
                latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
                last_error = exc
                self._log_call(
                    call_type=call_type,
                    temperature=temperature,
                    latency_ms=latency_ms,
                    input_tokens=0,
                    output_tokens=0,
                    status="error",
                    attempt=attempt,
                    error=_redact_secret(str(exc), self.api_key),
                )
                if attempt < self.max_retries:
                    time.sleep(self.retry_delay * (2 ** (attempt - 1)))

        assert last_error is not None
        raise last_error

    def _dispatch(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        json_mode: bool,
        call_type: str,
    ) -> tuple[str, int, int]:
        if self.provider == "mock":
            if self.mock_fn is not None:
                content = self.mock_fn(system_prompt, user_prompt)
            elif call_type == "validator":
                content = _default_mock_validator_response(user_prompt)
            else:
                content = json.dumps({"status": "mock", "call_type": call_type})
            in_tok = _estimate_tokens(system_prompt) + _estimate_tokens(user_prompt)
            out_tok = _estimate_tokens(content)
            return content, in_tok, out_tok

        if self.provider in {"openai", "openrouter"}:
            return self._call_openai_compatible(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                json_mode=json_mode,
            )

        if self.provider == "gemini":
            return self._call_gemini(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                json_mode=json_mode,
            )

        raise ValueError(
            f"Unsupported LLM_PROVIDER '{self.provider}'. "
            "Supported providers: mock, openai, openrouter, gemini."
        )

    def _call_openai_compatible(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        json_mode: bool,
    ) -> tuple[str, int, int]:
        base_url = (
            "https://openrouter.ai/api/v1/chat/completions"
            if self.provider == "openrouter"
            else os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1/chat/completions")
        )
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.model or "gpt-4o-mini",
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(base_url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        content = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        in_tok = int(usage.get("prompt_tokens", _estimate_tokens(system_prompt + user_prompt)))
        out_tok = int(usage.get("completion_tokens", _estimate_tokens(content)))
        return content, in_tok, out_tok

    def _call_gemini(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        json_mode: bool,
    ) -> tuple[str, int, int]:
        model = self.model or "gemini-2.0-flash"
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent"
        )
        gen_config: dict[str, Any] = {"temperature": temperature}
        if json_mode:
            gen_config["responseMimeType"] = "application/json"

        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": gen_config,
        }
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        candidates = data.get("candidates", [])
        if not candidates:
            raise RuntimeError(f"Gemini returned no candidates: {data}")
        parts = candidates[0].get("content", {}).get("parts", [])
        content = "".join(part.get("text", "") for part in parts)
        usage = data.get("usageMetadata", {})
        in_tok = int(usage.get("promptTokenCount", _estimate_tokens(system_prompt + user_prompt)))
        out_tok = int(usage.get("candidatesTokenCount", _estimate_tokens(content)))
        return content, in_tok, out_tok

    def _log_call(
        self,
        call_type: str,
        temperature: float,
        latency_ms: float,
        input_tokens: int,
        output_tokens: int,
        status: str,
        attempt: int,
        error: str | None = None,
    ) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        record: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "provider": self.provider,
            "model": self.model or self.provider,
            "call_type": call_type,
            "temperature": temperature,
            "latency_ms": latency_ms,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "status": status,
            "attempt": attempt,
        }
        if error is not None:
            record["error"] = error
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
