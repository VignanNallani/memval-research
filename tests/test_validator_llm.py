"""Tests for System C (LLM validator) strict JSON parsing and fallbacks."""

import json
from pathlib import Path

from memval.llm_client import LLMClient
from memval.schema import Case
from memval.systems.validator_llm import LLMValidator, parse_validator_response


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


def test_parse_invalid_json_falls_back_safely() -> None:
    parsed, fallback = parse_validator_response("not json at all", num_memories=1)
    assert fallback is True
    assert parsed.label == "unrelated"
    assert parsed.target_memory_index is None


def test_parse_out_of_bounds_index_is_repaired() -> None:
    raw = '{"label": "duplicate", "target_memory_index": 99, "reasoning": "Dup"}'
    parsed, fallback = parse_validator_response(raw, num_memories=2)
    assert fallback is True
    assert parsed.label == "duplicate"
    assert parsed.target_memory_index is None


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
    )
    pred = validator.predict(case)
    assert pred.label == "contradiction"
    assert pred.action == "FLAG_CONFLICT"
    assert pred.target_memory_index == 0
    assert pred.parse_fallback_used is False
    assert pred.input_tokens > 0
    assert pred.output_tokens > 0
