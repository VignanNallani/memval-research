"""Tests for LLMClient mock mode, telemetry logging, and retries."""

import json
from pathlib import Path

import pytest

from memval.llm_client import LLMClient


def test_mock_client_logs_jsonl(tmp_path: Path) -> None:
    log_file = tmp_path / "calls.jsonl"
    client = LLMClient(provider="mock", log_path=log_file)
    resp = client.complete(
        system_prompt="You are a validator.",
        user_prompt="Existing memories:\n[0] User lives in Boston.\nNew statement: I moved to Seattle.",
        temperature=0.0,
        json_mode=True,
        call_type="validator",
    )

    payload = json.loads(resp.content)
    assert payload["label"] == "update"
    assert payload["target_memory_index"] == 0
    assert resp.input_tokens > 0
    assert resp.output_tokens > 0
    assert resp.latency_ms >= 0.0

    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    logged = json.loads(lines[0])
    assert logged["provider"] == "mock"
    assert logged["status"] == "ok"
    assert logged["input_tokens"] == resp.input_tokens
    assert logged["output_tokens"] == resp.output_tokens


def test_client_retries_before_succeeding(tmp_path: Path) -> None:
    attempts = {"count": 0}

    def flaky_mock(_sys: str, _usr: str) -> str:
        attempts["count"] += 1
        if attempts["count"] < 2:
            raise RuntimeError("transient error")
        return '{"label": "unrelated", "target_memory_index": null, "reasoning": "ok"}'

    log_file = tmp_path / "retry.jsonl"
    client = LLMClient(
        provider="mock",
        log_path=log_file,
        max_retries=3,
        retry_delay=0.0,
        mock_fn=flaky_mock,
    )
    resp = client.complete("sys", "usr")
    assert attempts["count"] == 2
    assert '"unrelated"' in resp.content

    lines = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert lines[0]["status"] == "error"
    assert lines[1]["status"] == "ok"


def test_non_mock_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with pytest.raises(ValueError, match="LLM_API_KEY is required"):
        LLMClient(provider="openai", api_key="")


def test_gemini_sends_api_key_in_header_not_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict = {}

    class FakeResponse:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict:
            return {
                "candidates": [
                    {"content": {"parts": [{"text": '{"label":"unrelated"}'}]}}
                ],
                "usageMetadata": {
                    "promptTokenCount": 12,
                    "candidatesTokenCount": 4,
                },
            }

    class FakeClient:
        def __init__(self, timeout: float) -> None:
            captured["timeout"] = timeout

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            pass

        def post(self, url: str, headers: dict, json: dict) -> FakeResponse:
            captured["url"] = url
            captured["headers"] = headers
            captured["payload"] = json
            return FakeResponse()

    monkeypatch.setattr("memval.llm_client.httpx.Client", FakeClient)

    secret = "test-gemini-secret"
    client = LLMClient(
        provider="gemini",
        model="gemini-2.5-flash",
        api_key=secret,
    )
    response = client._call_gemini("system", "user", 0.0, True)

    assert secret not in captured["url"]
    assert captured["headers"]["x-goog-api-key"] == secret
    assert captured["payload"]["generationConfig"]["responseMimeType"] == "application/json"
    assert response[0] == '{"label":"unrelated"}'
    assert response[1:] == (12, 4)


def test_api_key_is_redacted_from_error_telemetry(tmp_path: Path) -> None:
    secret = "test-secret-that-must-not-be-logged"

    def failing_mock(_system: str, _user: str) -> str:
        raise RuntimeError(f"simulated failure containing {secret}")

    log_file = tmp_path / "redaction.jsonl"
    client = LLMClient(
        provider="mock",
        api_key=secret,
        log_path=log_file,
        max_retries=1,
        mock_fn=failing_mock,
    )

    with pytest.raises(RuntimeError):
        client.complete("system", "user")

    log_text = log_file.read_text(encoding="utf-8")
    assert secret not in log_text
    assert "[REDACTED]" in log_text
