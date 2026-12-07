"""Tests for System C (LLM validator) strict JSON validation and safe failure."""

import json
from pathlib import Path

import pytest

from memval.llm_client import LLMClient
from memval.schema import Case
from memval.systems.validator_llm import (
    LLMValidator,
    ValidatorResponseError,
    parse_validator_response,
)


def test_parse_strict_json_succeeds_without_fallback() -> None:
    raw = json.dumps(
        {
            "label": "contradiction",
            "target_memory_index": 0,
            "reasoning": "Incompatible city without temporal transition.",
        }
    )
    parsed, fallback = parse_validator_response(raw, num_memories=2)
    assert fallback is False
    assert parsed.label == "contradiction"
    assert parsed.target_memory_index == 0


def test_parse_valid_unrelated_with_null_target() -> None:
    raw = json.dumps(
        {
            "label": "unrelated",
            "target_memory_index": None,
            "reasoning": "New hobby is unrelated to existing city memory.",
        }
    )
    parsed, fallback = parse_validator_response(raw, num_memories=0)
    assert fallback is False
    assert parsed.label == "unrelated"
    assert parsed.target_memory_index is None


def test_parse_fenced_json_triggers_fallback_recovery() -> None:
    raw = (
        "Here is the classification:\n"
        "```json\n"
        '{"label": "update", "target_memory_index": 1, "reasoning": "Moved cities."}\n'
        "```"
    )
    parsed, fallback = parse_validator_response(raw, num_memories=2)
    assert fallback is True
    assert parsed.label == "update"
    assert parsed.target_memory_index == 1


@pytest.mark.parametrize("label", ["duplicate", "update", "contradiction"])
def test_parse_rejects_null_target_for_non_unrelated(label: str) -> None:
    raw = json.dumps(
        {
            "label": label,
            "target_memory_index": None,
            "reasoning": "Missing target.",
        }
    )
    with pytest.raises(ValidatorResponseError, match="non-null"):
        parse_validator_response(raw, num_memories=2)


def test_parse_rejects_non_null_target_for_unrelated() -> None:
    raw = json.dumps(
        {
            "label": "unrelated",
            "target_memory_index": 0,
            "reasoning": "Unrelated should not target a memory.",
        }
    )
    with pytest.raises(ValidatorResponseError, match="target_memory_index=null"):
        parse_validator_response(raw, num_memories=2)


@pytest.mark.parametrize("bad_index", [-1, 2, 99])
def test_parse_rejects_out_of_range_target(bad_index: int) -> None:
    raw = json.dumps(
        {
            "label": "duplicate",
            "target_memory_index": bad_index,
            "reasoning": "Out of range index.",
        }
    )
    with pytest.raises(ValidatorResponseError, match="out of range"):
        parse_validator_response(raw, num_memories=2)


@pytest.mark.parametrize("bool_index", [True, False])
def test_parse_rejects_boolean_target_index(bool_index: bool) -> None:
    raw = json.dumps(
        {
            "label": "update",
            "target_memory_index": bool_index,
            "reasoning": "Boolean index.",
        }
    )
    with pytest.raises(ValidatorResponseError, match="cannot be a boolean"):
        parse_validator_response(raw, num_memories=2)


@pytest.mark.parametrize("label", ["duplicate", "update", "contradiction"])
def test_parse_rejects_non_unrelated_when_memories_empty(label: str) -> None:
    raw = json.dumps(
        {
            "label": label,
            "target_memory_index": 0,
            "reasoning": "No existing memories exist.",
        }
    )
    with pytest.raises(ValidatorResponseError, match="only 'unrelated' is valid"):
        parse_validator_response(raw, num_memories=0)


def test_parse_rejects_invalid_json() -> None:
    with pytest.raises(ValidatorResponseError, match="not valid JSON"):
        parse_validator_response("not json at all", num_memories=1)


def test_parse_rejects_invalid_label() -> None:
    raw = json.dumps(
        {
            "label": "conflict",
            "target_memory_index": 0,
            "reasoning": "Invalid label name.",
        }
    )
    with pytest.raises(ValidatorResponseError, match="Invalid validator response schema"):
        parse_validator_response(raw, num_memories=1)


@pytest.mark.parametrize(
    "payload",
    [
        {"target_memory_index": None, "reasoning": "Missing label."},
        {"label": "unrelated", "reasoning": "Missing target_memory_index."},
        {"label": "unrelated", "target_memory_index": None},
        {"label": "unrelated", "target_memory_index": None, "reasoning": "ok", "extra": 1},
    ],
)
def test_parse_rejects_missing_or_extra_fields(payload: dict) -> None:
    with pytest.raises(ValidatorResponseError, match="Invalid validator response schema"):
        parse_validator_response(json.dumps(payload), num_memories=1)


def test_validator_predict_records_explicit_failure_on_invalid_output(tmp_path: Path) -> None:
    def bad_mock(_sys: str, _usr: str) -> str:
        return "malformed non-json response"

    client = LLMClient(provider="mock", log_path=tmp_path / "llm.jsonl", mock_fn=bad_mock)
    validator = LLMValidator(llm_client=client)
    case = Case(
        id="c_fail",
        existing_memories=["User lives in Rome."],
        new_statement="I play chess.",
        label="unrelated",
        source="manual",
        verified=True,
    )
    pred = validator.predict(case)
    assert pred.status == "validation_failed"
    assert pred.label is None
    assert pred.action is None
    assert pred.target_memory_index is None
    assert pred.error is not None and "not valid JSON" in pred.error
    assert pred.raw_response == "malformed non-json response"
    assert pred.parse_fallback_used is True


def test_validator_predict_raises_when_configured(tmp_path: Path) -> None:
    def bad_mock(_sys: str, _usr: str) -> str:
        return '{"label": "duplicate", "target_memory_index": null, "reasoning": "bad"}'

    client = LLMClient(provider="mock", log_path=tmp_path / "llm.jsonl", mock_fn=bad_mock)
    validator = LLMValidator(llm_client=client, raise_on_error=True)
    case = Case(
        id="c_fail_raise",
        existing_memories=["User lives in Rome."],
        new_statement="I live in Rome.",
        label="duplicate",
        source="manual",
        verified=True,
        target_memory_index=0,
    )
    with pytest.raises(ValidatorResponseError, match="non-null"):
        validator.predict(case)


def test_validator_predict_with_mocked_llm(tmp_path: Path) -> None:
    def mock_fn(_sys: str, _usr: str) -> str:
        return json.dumps(
            {
                "label": "contradiction",
                "target_memory_index": 0,
                "reasoning": "Vegan vs bacon cheeseburgers without temporal cue.",
            }
        )

    client = LLMClient(provider="mock", log_path=tmp_path / "llm.jsonl", mock_fn=mock_fn)
    validator = LLMValidator(llm_client=client)
    case = Case(
        id="c1",
        existing_memories=["User is vegan."],
        new_statement="I eat bacon cheeseburgers every Friday.",
        label="contradiction",
        source="manual",
        verified=True,
        target_memory_index=0,
    )
    pred = validator.predict(case)
    assert pred.status == "ok"
    assert pred.label == "contradiction"
    assert pred.action == "FLAG_CONFLICT"
    assert pred.target_memory_index == 0
    assert pred.parse_fallback_used is False
    assert pred.input_tokens > 0
    assert pred.output_tokens > 0
