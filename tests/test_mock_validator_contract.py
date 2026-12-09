import json

import pytest

from memval.llm_client import LLMClient


VALID_LABELS = {"duplicate", "update", "contradiction", "unrelated"}


@pytest.mark.parametrize(
    "prompt",
    [
        "Existing memories:\n[0] User lives in Oslo.\nNew statement: I moved to Kyoto last week.",
        "Existing memories:\n[0] User enjoys chess.\n[1] User works as a designer.\nNew statement: User enjoys playing chess.",
        "Existing memories:\n[0] User owns a bicycle.\nNew statement: User recently started learning piano.",
    ],
)
def test_default_mock_returns_valid_contract(prompt):
    client = LLMClient(provider="mock")

    response = client.complete(
        system_prompt="You are a validator.",
        user_prompt=prompt,
        temperature=0.0,
        json_mode=True,
        call_type="validator",
    )

    result = json.loads(response.content)

    assert result["label"] in VALID_LABELS
    assert isinstance(result["reasoning"], str)

    target = result["target_memory_index"]
    if target is not None:
        assert isinstance(target, int)
        assert 0 <= target < 2


def test_default_mock_is_deterministic():
    client = LLMClient(provider="mock")
    prompt = (
        "Existing memories:\n"
        "[0] User enjoys chess.\n"
        "New statement: User enjoys playing chess."
    )

    first = client.complete(
        "sys", prompt, call_type="validator", json_mode=True
    ).content
    second = client.complete(
        "sys", prompt, call_type="validator", json_mode=True
    ).content

    assert json.loads(first) == json.loads(second)


def test_default_mock_handles_empty_memory_context():
    client = LLMClient(provider="mock")
    response = client.complete(
        system_prompt="You are a validator.",
        user_prompt=(
            "Existing memories:\n"
            "New statement: User recently learned piano."
        ),
        temperature=0.0,
        json_mode=True,
        call_type="validator",
    )

    result = json.loads(response.content)

    assert result["label"] == "unrelated"
    assert result["target_memory_index"] is None
